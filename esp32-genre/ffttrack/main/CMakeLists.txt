set(G ${CMAKE_CURRENT_LIST_DIR}/../../../stm32-fft)
idf_component_register(SRCS main.c ${G}/lac.c ${G}/genre_tables.c INCLUDE_DIRS . ${G}
    PRIV_REQUIRES fatfs sdmmc esp_driver_sdspi esp_driver_spi esp_driver_gpio esp_timer esp_driver_usb_serial_jtag esp_rom)
