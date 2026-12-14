#include "focus.h"
#include "bt.h"
#include "story_math.h"
#include "topic_prior.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace bt {

static bool letter(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
unsigned WordGuard::edge(unsigned index, uint16_t id) const {
    const auto &n = nodes[index];
    unsigned lo = n.first, hi = lo + n.count();
    while (lo < hi) {
        unsigned mid = (lo + hi) >> 1;
        if (nodes[mid].token == id) return mid;
        if (nodes[mid].token < id)
            lo = mid + 1;
        else
            hi = mid;
    }
    return 0;
}

bool WordGuard::load(const void *data, size_t bytes, Engine &eng, const uint16_t *order) {
    nodes = nullptr;
    enabled = false;
    if (!bytes || bytes % sizeof(Node)) return false;
    auto p = static_cast<const Node *>(data);
    const unsigned count = bytes / sizeof(Node);
    unsigned next = 1;
    if (p[0].token || !p[0].count()) return false;
    for (unsigned i = 0; i < count; i++) {
        if (i >= next || p[i].token >= V || (i && !p[i].token) ||
            (p[i].count() ? p[i].first != next : !p[i].terminal()) || next + p[i].count() > count)
            return false;
        for (unsigned j = next + 1; j < next + p[i].count(); ++j)
            if (p[j - 1].token >= p[j].token) return false;
        next += p[i].count();
    }
    if (next != count) return false;
    inverse = eng.inverse;
    tokens = order;
    nodes = p;
    for (int j = 0; j < 8; j++) {
        spaced[j] = {};
        start[j] = {};
    }
    marks = {};
    contractions = {};
    for (unsigned i = 0; i < V; i++) {
        int len;
        const char *s = eng.piece(i, &len);
        auto is = [&](const char *a) {
            return size_t(len) == std::strlen(a) && !std::memcmp(s, a, len);
        };
        Kind k = Other;
        if (!i)
            k = End;
        else if (is(" "))
            k = Space;
        else if (is("\n"))
            k = Line;
        else if (is(".") || is("!") || is("?"))
            k = Stop;
        else if (is(","))
            k = Mark;
        else if (is(" \""))
            k = Open;
        else if (is("\""))
            k = Quote;
        else if (is(".\"") || is("!\"") || is("?\"") || is(",\""))
            k = Close;
        else if (is("'s") || is("'ll") || is("'t") || is("'re") || is("'m"))
            k = Suffix;
        else if (letter(s[0]))
            k = Plain;
        else if (len > 1 && s[0] == ' ' && letter(s[1]))
            k = Spaced;
        kind[i] = k;
        const auto leaf = inverse[i];
        if (k == Mark || k == Stop) marks.add(leaf);
        if (k == Suffix && i != 418) contractions.add(leaf);
        const unsigned child = edge(0, i);
        for (int j = 0; j < 8; ++j) {
            if (child && nodes[child].tail() <= j) {
                if (k == Spaced) spaced[j].add(leaf);
                if (k == Plain) start[j].add(leaf);
            }
            if (k == Open && j) spaced[j].add(leaf);
            if (k == Quote && j) start[j].add(leaf);
        }
    }
    return true;
}

void WordGuard::begin(Engine &eng, const char *text, int budget) {
    words = length = steps = at = 0;
    available = budget;
    last = End;
    quoted = false;
    if (!ready() || !enabled) return;
    // Frequent story subjects in the training split. Discount introducing
    // them from scratch, never prevent the model from choosing them.
    unmentioned = {};
    for (auto id : topic_prior) unmentioned.add(inverse[id]);
    // A small set of content words from this request only. Include names
    // even when their spelling does not occur in the training set.
    const char *s = text;
    while (*s) {
        if (!letter(*s)) {
            if (*s == '"') quoted = !quoted;
            ++s;
            continue;
        }
        const char *a = s;
        while (letter(*s)) ++s;
        int n = int(s - a);
        if (n < 3 || n > 17) continue;
        for (auto id : topic_prior) {
            int len;
            const char *p = eng.piece(id, &len); // includes a leading space
            if (len != n + 1 && !(len == n && (a[n - 1] | 32) == 's')) continue;
            int j = 1;
            while (j < len && (p[j] | 32) == (a[j - 1] | 32)) ++j;
            if (j == len) unmentioned.remove(inverse[id]);
        }
        char word[20] = " ";
        std::memcpy(word + 1, a, n);
        uint16_t ids[MaxParts + 1];
        int size = eng.encode(word, ids, MaxParts + 1) - 1;
        if (size < 1) continue;
        unsigned cursor = 0;
        for (int j = 1; j <= size; j++) {
            cursor = edge(cursor, ids[j]);
            if (!cursor) break;
        }
        if (cursor && (nodes[cursor].flags & 0x4000)) continue;
        bool seen = false;
        for (int j = 0; j < words; j++)
            if (subject[j].n == size && !std::memcmp(subject[j].ids, ids + 1, size * 2))
                seen = true;
        if (seen) continue;
        if (words == MaxWords) {
            std::memmove(subject, subject + 1, sizeof(Word) * (words - 1));
            --words;
        }
        Word &w = subject[words++];
        w.n = size;
        std::memcpy(w.ids, ids + 1, size * 2);
        w.hits = 0;
        w.last = -100;
    }
    if (s != text) {
        char c = s[-1];
        last = c == ' '                           ? Space
               : c == '"'                         ? (quoted ? Quote : Close)
               : c == ','                         ? Mark
               : c == '.' || c == '!' || c == '?' ? Stop
                                                  : Suffix;
    }
}

void WordGuard::boost(uint16_t id, float value) {
    const auto leaf = inverse[id];
    touched[touched_count++] = leaf;
    bias[leaf] += value;
    group_bias[leaf >> 5] = std::max(group_bias[leaf >> 5], value * .75f);
}

void WordGuard::choices() {
    while (touched_count) bias[touched[--touched_count]] = 0;
    std::memset(group_bias, 0, sizeof(group_bias));
    legal = {};
    const int tail = std::min(7, std::max(0, available - 1));
    if (at && nodes[at].terminal() && nodes[at].tail()) {
        legal.add(inverse[418]); // Mandatory suffix of an incomplete negation.
        return;
    }
    bool boundary = !length || (at && nodes[at].terminal());
    // Include a user spelling if the model has selected its prefix.
    for (int j = 0; j < words; j++) {
        auto &w = subject[j];
        if (length > 0 && length <= w.n && !std::memcmp(prefix, w.ids, 2 * length)) {
            if (length == w.n)
                boundary = true;
            else if (w.n - length <= available) {
                legal.add(inverse[w.ids[length]]);
                boost(w.ids[length], length > 1 ? 4.f : 3.25f);
            }
        }
    }
    if (at) {
        const auto &n = nodes[at];
        for (unsigned j = 0; j < n.count(); ++j) {
            const Node &child = nodes[n.first + j];
            if (child.tail() <= tail) legal.add(inverse[child.token]);
        }
    }
    if (boundary) {
        if (last == Space || last == Line || last == Open || last == End || last == Quote) {
            legal.merge(start[tail]);
        } else {
            legal.merge(spaced[tail]);
            if (length || last == Suffix) {
                legal.merge(marks);
                if (length) legal.merge(contractions);
            }
            if (last == Stop || last == Close) legal.add(inverse[0]);
            for (int j = 0; j < words; j++) {
                const auto &w = subject[j];
                if (w.n > available) continue;
                legal.add(inverse[w.ids[0]]);
                const int ago = steps - w.last;
                float b = ago < 6       ? -1.1f
                          : ago < 13    ? .25f
                          : w.hits == 0 ? 2.35f
                          : w.hits < 3  ? 1.15f
                                        : .45f;
                if (w.n > 1) b *= .75f;
                boost(w.ids[0], b);
            }
        }
        // ASCII punctuation and spacing. Byte-level fragments cannot
        // introduce malformed UTF-8. Do not open unbounded empty lines.
        const bool line = last == Stop || last == Close ||
                          (last == Line && steps >= 2 && kind[history[steps - 2]] != Line);
        if (line && tail) legal.add(inverse[199]);
        if (quoted && (length || last == Suffix)) {
            for (uint16_t id : {416, 422, 478, 551}) legal.add(inverse[id]);
        }
        if (quoted && (last == Stop || last == Mark)) legal.add(inverse[2]);
    }
    // Discount exact n-gram recurrences. Words in the original prompt
    // remain available even after a previous mention.
    for (int i = std::max(3, steps - Recent); i < steps; ++i) {
        if (history[i - 1] != history[steps - 1]) continue;
        if (history[i - 2] != history[steps - 2]) continue;
        boost(history[i], history[i - 3] == history[steps - 3] ? -3.6f : -.72f);
    }
}

void WordGuard::take(uint16_t id) {
    Kind k = kind[id];
    if (k == Spaced || k == Plain) {
        if (k == Spaced) {
            at = 0;
            length = 0;
        }
        at = (at || !length) ? edge(at, id) : 0;
        if (length < MaxParts) prefix[length++] = id;
        for (int j = 0; j < words; j++) {
            auto &w = subject[j];
            if (length == w.n && !std::memcmp(prefix, w.ids, length * 2)) {
                w.hits++;
                w.last = steps;
            }
        }
    } else {
        at = length = 0;
        if (k == Open || k == Quote) quoted = !quoted;
        if (k == Close || k == End) quoted = false;
    }
    last = (k == Quote && !quoted) ? Close : k;
    unmentioned.remove(inverse[id]);
    if (steps < 256) history[steps++] = id;
    --available;
}

uint16_t WordGuard::sample(Story &net, double draw) {
    choices();
    unsigned only = V;
    for (unsigned g = 0; g < 64; ++g) {
        uint32_t mask = legal.lane[g];
        if (!mask) continue;
        if (only != V || (mask & (mask - 1))) {
            only = V;
            break;
        }
        only = 32 * g + __builtin_ctz(mask);
    }
    if (only != V) {
        const auto id = tokens[only];
        take(id);
        return id;
    }

    const float scale = net.quantize(net.hidden_, net.dim_);
    net.logits(net.groups_, 0, 64, scale);
    struct Group {
        unsigned index;
        float logit, rank;
    };
    Group best[4];
    unsigned count = 0;
    // Insert in descending order, preserving lower group IDs on ties.
    for (unsigned g = 0; g < 64; ++g) {
        if (!legal.lane[g]) continue;
        float rank = net.scores_[g] + group_bias[g];
        if (count == 4 && rank <= best[3].rank) continue;
        unsigned pos = count < 4 ? count++ : 3;
        while (pos && best[pos - 1].rank < rank) {
            best[pos] = best[pos - 1];
            --pos;
        }
        best[pos] = {g, net.scores_[g], rank};
    }

    uint16_t ids[128];
    float scores[128];
    unsigned used = 0;
    float peak = -1e9f;
    for (unsigned b = 0; b < count; ++b) {
        const auto [g, logit, rank] = best[b];
        if (b >= 2 && rank < peak - 2.6f) break;
        net.logits(net.children_, g * 32, 32, scale);
        float max = -1e9f;
        for (int i = 0; i < 32; ++i) max = std::max(max, net.scores_[i]);
        float sum = 0;
        for (int i = 0; i < 32; ++i) sum += story_exp(net.scores_[i] - max);
        const float offset = logit - max - std::log(sum);
        uint32_t mask = legal.lane[g];
        while (mask) {
            unsigned i = __builtin_ctz(mask);
            mask &= mask - 1;
            const unsigned leaf = g * 32 + i;
            ids[used] = tokens[leaf];
            const float penalty = words && unmentioned.has(leaf) ? (words > 1 ? 2.25f : 1.f) : 0.f;
            scores[used] = net.scores_[i] + offset + bias[leaf] - penalty;
            peak = std::max(peak, scores[used++]);
        }
    }
    if (!used) return 0;
    std::memcpy(net.scores_, scores, sizeof(float) * used);
    const uint16_t id = ids[net.pick(used, draw)];
    take(id);
    return id;
}
} // namespace bt
