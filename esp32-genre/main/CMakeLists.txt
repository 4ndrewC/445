# The pipeline is the same portable C as on the STM32 (../../stm32-fft); only main.c is ESP32-specific.
set(G ${CMAKE_CURRENT_LIST_DIR}/../../stm32-fft)
if(NOT CLIP_DIR)                      # folder with genre_clip.c/.h (tools/run.py makes one per clip)
    set(CLIP_DIR ${G})
endif()
idf_component_register(
    SRCS main.c ${G}/genre.c ${G}/melspec.c ${G}/lac.c ${G}/cnn.c ${G}/genre_model.c ${G}/genre_tables.c
         ${CLIP_DIR}/genre_clip.c
    INCLUDE_DIRS ${CLIP_DIR} ${G}
    PRIV_REQUIRES esp_timer)
target_compile_definitions(${COMPONENT_LIB} PRIVATE GENRE_ONE_PASS)
