idf_component_register(
    SRCS "main.cpp" "../../core/bt.cpp" "../../core/story.cpp"
         "../../core/story_dot.S" "../../core/focus.cpp"
    INCLUDE_DIRS "../../core"
    PRIV_REQUIRES esp_driver_uart esp_timer esp_psram esp_app_format esp_hw_support
                  spi_flash mbedtls esp_partition
)
target_compile_features(${COMPONENT_LIB} PRIVATE cxx_std_17)
target_compile_options(${COMPONENT_LIB} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
if(BT_EXTRA_CACHE)
    target_compile_definitions(${COMPONENT_LIB} PRIVATE BT_EXTRA_CACHE)
endif()

set(model "${PROJECT_DIR}/../models/booltree30.q8")
if(NOT EXISTS "${model}" OR NOT EXISTS "${model}.json")
    message(FATAL_ERROR "Missing ${model} or its .json metadata.")
endif()
file(READ "${model}.json" metadata)
string(JSON expected_sha GET "${metadata}" sha256)
string(JSON expected_bytes GET "${metadata}" file_bytes)
file(SIZE "${model}" bytes)
file(SHA256 "${model}" sha)
if(NOT sha STREQUAL expected_sha OR NOT bytes EQUAL expected_bytes OR bytes GREATER 0x6f0000)
    message(FATAL_ERROR "Model digest or size mismatch, or model exceeds the flash partition")
endif()
configure_file("${model}" "${CMAKE_BINARY_DIR}/model.q8" COPYONLY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${model}.json")
target_compile_definitions(${COMPONENT_LIB} PRIVATE BT_MODEL_SHA="${sha}" BT_MODEL_BYTES=${bytes})
esptool_py_flash_to_partition(flash model "${CMAKE_BINARY_DIR}/model.q8")
