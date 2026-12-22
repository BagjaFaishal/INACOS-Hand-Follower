idf_component_register(
    SRCS "inacos_camera.c"
    INCLUDE_DIRS "."
    PRIV_REQUIRES
        mqtt
        json
        esp_psram
        esp_wifi
        esp_event
        esp_netif
        esp_timer
        nvs_flash
        lwip
)