cmake_minimum_required(VERSION 3.16)
set(COMPONENTS main)      # only what main needs: no WiFi, Bluetooth or network components
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(esp32_genre)
