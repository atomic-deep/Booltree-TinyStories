#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <new>

#include "bt.h"
#include "driver/uart.h"
#include "esp_app_desc.h"
#include "esp_chip_info.h"
#include "esp_flash.h"
#include "esp_heap_caps.h"
#include "esp_partition.h"
#include "esp_private/esp_clk.h"
#include "esp_psram.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "mbedtls/sha256.h"

namespace {
constexpr auto port = UART_NUM_0;
constexpr int baud = 2000000;
constexpr uint32_t internal = MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT;
unsigned model_size;
char model_sha[65];
bt::Engine *engine;
constexpr unsigned cache_size = 166592;
alignas(64) uint8_t cache_buf[cache_size];
void *extra[6];
unsigned blocks;
constexpr unsigned limit = 256;
uint16_t tokens[limit];
uint32_t latency[limit];

void hex(char *dest, const uint8_t *data, unsigned size) {
    constexpr char digits[] = "0123456789abcdef";
    for (unsigned i = 0; i < size; ++i) {
        *dest++ = digits[data[i] >> 4];
        *dest++ = digits[data[i] & 15];
    }
    *dest = 0;
}

void memory() {
    printf("BT memory sram_heap=%u sram_free=%u sram_min=%u sram_largest=%u "
           "psram_heap=%u psram_free=%u psram_min=%u psram_largest=%u stack_min=%u\n",
           unsigned(heap_caps_get_total_size(internal)),
           unsigned(heap_caps_get_free_size(internal)),
           unsigned(heap_caps_get_minimum_free_size(internal)),
           unsigned(heap_caps_get_largest_free_block(internal)),
           unsigned(heap_caps_get_total_size(MALLOC_CAP_SPIRAM)),
           unsigned(heap_caps_get_free_size(MALLOC_CAP_SPIRAM)),
           unsigned(heap_caps_get_minimum_free_size(MALLOC_CAP_SPIRAM)),
           unsigned(heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM)),
           unsigned(uxTaskGetStackHighWaterMark(nullptr)));
}

void info() {
    esp_chip_info_t chip;
    esp_chip_info(&chip);
    char sha[65];
    uint32_t flash;
    ESP_ERROR_CHECK(esp_flash_get_size(nullptr, &flash));
    const auto *app = esp_app_get_description();
    hex(sha, app->app_elf_sha256, 32);
    printf("BT info protocol=1 target=%s rev=%u cores=%u cpu_hz=%d xtal_hz=%d "
           "psram_bytes=%u psram_mhz_config=%d flash_bytes=%u flash_mhz_config=%s idf=%s "
           "elf_sha256=%s model_bytes=%u model_sha256=%s story_count=%u story_index=%u "
           "word_guard=%u\n",
           CONFIG_IDF_TARGET, unsigned(chip.revision), unsigned(chip.cores), esp_clk_cpu_freq(),
           esp_clk_xtal_freq(), unsigned(esp_psram_get_size()), CONFIG_SPIRAM_SPEED,
           unsigned(flash), CONFIG_ESPTOOLPY_FLASHFREQ, app->idf_ver, sha, model_size,
           model_size ? model_sha : "-", engine->story_count, engine->story_index,
           unsigned(engine->guard.ready()));
    memory();
}

TaskHandle_t worker;
void run_worker(void *) {
    for (;;) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        engine->story.worker();
    }
}

void start_worker() {
    if (!worker) return;
    engine->story.begin_parallel();
    xTaskNotifyGive(worker);
}

void stage_model() { engine->story.cache(cache_buf, cache_size, extra, blocks); }

void configure(unsigned fast, unsigned bytes) {
    if (fast != 1 || bytes != cache_size) {
        puts("BT error invalid_config");
        return;
    }
    printf("BT config variant=%u width=%u cache_bytes=%u fast=1 engine_bytes=%u "
           "extra_bytes=%u projection_bytes=%u cached_heads=%u kv_bytes=%u parallel=%u\n",
           engine->variant, engine->story.dim(), cache_size, unsigned(sizeof(*engine)),
           unsigned(blocks * bt::Story::block_bytes()), unsigned(engine->story.projection_bytes()),
           engine->story.cached_heads(), unsigned(engine->story.kv_capacity()),
           unsigned(worker != nullptr));
}

void sampling(unsigned index, unsigned temperature, unsigned min_p, unsigned top_p,
              unsigned guard) {
    if (index >= engine->story_count || temperature < 20 || temperature > 150 || min_p > 50 ||
        top_p < 10 || top_p > 100 || guard > 1 || (guard && !engine->guard.ready())) {
        puts("BT error invalid_sampling");
        return;
    }
    engine->story.temperature = temperature * .01f;
    engine->story.min_p = min_p * .01f;
    engine->story.top_p = top_p * .01f;
    engine->guard.enabled = guard;
    printf("BT sampling index=%u temperature=%u min_p=%u top_p=%u%s\n", index, temperature, min_p,
           top_p, guard ? " guard=1" : "");
}

bool boot_model() {
    const auto *part =
        esp_partition_find_first(ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY, "model");
    if (!part || part->size < BT_MODEL_BYTES) return false;
    auto *blob = static_cast<uint8_t *>(
        heap_caps_aligned_alloc(64, BT_MODEL_BYTES, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    if (!blob) return false;
    alignas(16) uint8_t tmp[4096];
    for (unsigned pos = 0; pos < BT_MODEL_BYTES; pos += sizeof(tmp)) {
        const auto bytes = std::min<size_t>(sizeof(tmp), BT_MODEL_BYTES - pos);
        if (esp_partition_read(part, pos, tmp, bytes) != ESP_OK) return false;
        memcpy(blob + pos, tmp, bytes);
    }
    uint8_t digest[32];
    if (mbedtls_sha256(blob, BT_MODEL_BYTES, digest, 0) != 0) return false;
    hex(model_sha, digest, 32);
    if (strcmp(model_sha, BT_MODEL_SHA) || !engine->load(blob, BT_MODEL_BYTES)) return false;
#ifdef BT_EXTRA_CACHE
    constexpr auto bytes = bt::Story::block_bytes();
    constexpr auto reserve = 28 * 1024;
    for (auto &buf : extra) {
        if (heap_caps_get_free_size(internal) < reserve + bytes + 256)
            break;
        buf = heap_caps_aligned_alloc(16, bytes, internal);
        if (!buf) break;
        ++blocks;
    }
#endif
    stage_model();
#if defined(CONFIG_ESP_MAIN_TASK_AFFINITY_CPU0) && !defined(CONFIG_FREERTOS_UNICORE)
    constexpr unsigned stack = 6144;
    if (heap_caps_get_free_size(internal) >= 24 * 1024 + stack + 1024 &&
        heap_caps_get_largest_free_block(internal) >= stack + 256) {
        if (xTaskCreatePinnedToCore(run_worker, "bt_head", stack, nullptr, 2, &worker, 1) != pdPASS)
            worker = nullptr;
    }
#endif
    model_size = BT_MODEL_BYTES;
    return true;
}

void run(unsigned seed, unsigned count, unsigned mode, const char *text) {
    const bool stop_eos = mode == 2;
    if (!count || count > limit || (mode && !stop_eos) || strlen(text) > 1023) {
        puts("BT error invalid_run");
        return;
    }
    uint16_t prompt[1024];
    const auto start = esp_timer_get_time();
    const int n = engine->encode(text, prompt, 1024);
    const auto encoded = esp_timer_get_time();
    if (n < 1) {
        puts("BT error tokenize_failed");
        return;
    }
    engine->reset(seed);
    if (engine->guard.enabled) engine->guard.begin(*engine, text, count);
    start_worker();
    // Give the idle task time to feed the watchdog during long requests.
    int64_t next_yield = start + 10000000;
    auto yield_if_due = [&](int64_t now) {
        if (now >= next_yield) {
            engine->story.end_parallel();
            vTaskDelay(1);
            start_worker();
            next_yield = now + 10000000;
        }
    };
    for (int i = 0; i < n; ++i) {
        engine->consume(prompt[i]);
        if ((i + 1) % 32 == 0) yield_if_due(esp_timer_get_time());
    }
    int64_t state_us = 0, head_us = 0;
    const auto decode = esp_timer_get_time();
    int64_t prev = decode, first = 0;
    for (unsigned i = 0; i < count; ++i) {
        yield_if_due(prev);
        tokens[i] = engine->sample();
        const auto sampled = esp_timer_get_time();
        if (!i) first = sampled;
        // Timed decoding consumes the last selection too, including EOS.
        engine->consume(tokens[i]);
        const auto now = esp_timer_get_time();
        head_us += sampled - prev;
        state_us += now - sampled;
        latency[i] = now - prev;
        prev = now;
        if (stop_eos && tokens[i] == 0) {
            count = i + 1;
            break;
        }
    }
    const auto end = esp_timer_get_time();
    engine->story.end_parallel();
    printf("BT text ");
    for (unsigned i = 0; i < count; ++i) {
        int len = 0;
        const auto *piece = reinterpret_cast<const uint8_t *>(engine->piece(tokens[i], &len));
        char buf[129];
        while (len > 0) {
            const int take = std::min(len, 64);
            hex(buf, piece, take);
            fputs(buf, stdout);
            len -= take;
            piece += take;
        }
    }
    puts("");
    ESP_ERROR_CHECK(uart_wait_tx_done(port, pdMS_TO_TICKS(2000)));
    const auto output = esp_timer_get_time();
    // Protocol v1 reports transformer state updates under the legacy gru_us key.
    printf("BT timing tokenize_us=%" PRId64 " prefill_us=%" PRId64 " ttft_us=%" PRId64
           " decode_us=%" PRId64 " output_us=%" PRId64 " gru_us=%" PRId64
           " fetch_us=0 head_us=%" PRId64 " select_us=0 cache_hits=0\n",
           encoded - start, decode - encoded, first - start, end - decode, output - end, state_us,
           head_us);
    printf("BT input");
    for (int i = 0; i < n; ++i) printf(" %u", unsigned(prompt[i]));
    puts("");
    for (unsigned i = 0; i < count; ++i) {
        printf("BT token %u %u\n", unsigned(tokens[i]), unsigned(latency[i]));
    }
    memory();
    puts("BT done");
}

void command(const char *line) {
    unsigned bytes;
    unsigned seed, count, mode, fast, idx, temp, floor_p, nucleus, guard = 0;
    int start = 0;
    if (strcmp(line, "info") == 0)
        info();
    else if (!model_size)
        puts("BT error no_model");
    else if (sscanf(line, "config %u %u", &fast, &bytes) == 2)
        configure(fast, bytes);
    else if (sscanf(line, "sampling %u %u %u %u %u", &idx, &temp, &floor_p, &nucleus, &guard) >= 4)
        sampling(idx, temp, floor_p, nucleus, guard);
    else if (sscanf(line, "run %u %u %u%n", &seed, &count, &mode, &start) == 3 && start > 0 &&
             line[start] == ' ') {
        ESP_ERROR_CHECK(heap_caps_monitor_local_minimum_free_size_start());
        run(seed, count, mode, line + start + 1);
        ESP_ERROR_CHECK(heap_caps_monitor_local_minimum_free_size_stop());
    } else
        puts("BT error unknown_command");
}
} // namespace

extern "C" void app_main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    ESP_ERROR_CHECK(uart_driver_install(port, 4096, 0, 0, nullptr, 0));
    ESP_ERROR_CHECK(uart_set_baudrate(port, baud));
    auto *buf = heap_caps_aligned_alloc(16, sizeof(bt::Engine), internal);
    ESP_ERROR_CHECK(buf ? ESP_OK : ESP_ERR_NO_MEM);
    engine = new (buf) bt::Engine();
    if (!boot_model())
        puts("Boot failed. Check PSRAM and flash the complete firmware with the model.");
    puts("\nBT ready");
    char line[2048];
    unsigned used = 0;
    while (true) {
        char ch;
        if (uart_read_bytes(port, &ch, 1, portMAX_DELAY) != 1 || ch == '\r') continue;
        if (ch != '\n') {
            if (used < sizeof(line)) line[used++] = ch;
        } else {
            if (used == sizeof(line))
                puts("BT error command_too_long");
            else if (used) {
                line[used] = 0;
                command(line);
            }
            used = 0;
        }
    }
}
