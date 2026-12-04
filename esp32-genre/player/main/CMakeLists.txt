# Options (cache variables, set by tools/flash_player.py with idf.py -D ...):
#   PLAYER_FFT=1    live spectrum: OLED bars and FFT packets for the PC viewer
#   PLAYER_MODEL=1  genre classifier: shared stm32-fft/genre.c, cnn.c and the model in genre_model.c
set(G ${CMAKE_CURRENT_LIST_DIR}/../../../stm32-fft)
set(srcs main.cpp spectrum.c ${G}/lac.c ${G}/genre_tables.c)
if(PLAYER_MODEL)
    list(APPEND srcs classify.c ${G}/genre.c ${G}/cnn.c ${G}/genre_model.c)
endif()
idf_component_register(SRCS ${srcs}
    INCLUDE_DIRS . ${G} ${CMAKE_CURRENT_LIST_DIR}/../../ffttrack/main
    PRIV_REQUIRES fatfs sdmmc esp_driver_sdspi esp_driver_spi esp_driver_gpio esp_driver_i2c esp_driver_i2s esp_timer esp_driver_usb_serial_jtag esp_rom)
if(PLAYER_FFT)
    target_compile_definitions(${COMPONENT_LIB} PRIVATE PLAYER_FFT=1)
endif()
if(PLAYER_MODEL)
    target_compile_definitions(${COMPONENT_LIB} PRIVATE PLAYER_MODEL=1)
    # genre.c reads the frames classify.c already computed and stored, instead of computing them again (see classify.c)
    set_source_files_properties(${G}/genre.c PROPERTIES COMPILE_DEFINITIONS "melspec_frame=cls_stored_frame")
endif()
