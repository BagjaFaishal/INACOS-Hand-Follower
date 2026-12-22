/* INACOS ESP32-S3 N16R8 + OV5640
 * ESP-IDF 5.5.7 / esp32-camera 2.2.0
 * STREAM_MODE 1 = direct TCP; 0 = camera-only benchmark.
 * WIFI_USE_SOFTAP 1 = ESP32 access point; 0 = existing Wi-Fi station.
 * TCP wire format unchanged: existing Python viewer is compatible.
 * Set CONFIG_CAMERA_PSRAM_DMA=y in sdkconfig (tested configuration).
 * Local trusted network only, one simultaneous stream viewer.
 */
#include <stdio.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/event_groups.h"
#include "esp_camera.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "esp_psram.h"
#include "esp_heap_caps.h"
#include "esp_err.h"
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "freertos/semphr.h"
#include "lwip/sockets.h"
#include "lwip/tcp.h"
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <stdlib.h>
#include "nvs_flash.h"
#include "sdkconfig.h"
#include "mqtt_client.h"
#include "cJSON.h"

#define STREAM_MODE       1
#define TCP_PORT          5001
#define MAX_JPEG_BYTES    (64 * 1024)
#define SEND_DEADLINE_US  1000000LL
#define WIFI_SSID         "SSID_WIFI"
#define WIFI_PASSWORD     "PASSWORD_WIFI"

// 1: laptop connects directly to ESP32. 0: connect to an existing AP.
#define WIFI_USE_SOFTAP   1
#define WIFI_AP_SSID      "INACOS-CAMERA"
#define WIFI_AP_PASSWORD  "GantiPasswordIni" // Change before flashing (8-63 chars).
#define WIFI_AP_CHANNEL   6

#if WIFI_USE_SOFTAP
_Static_assert(sizeof(WIFI_AP_PASSWORD) >= 9 && sizeof(WIFI_AP_PASSWORD) <= 64,
               "SoftAP password must be 8-63 characters");
_Static_assert(sizeof(WIFI_AP_SSID) >= 2 && sizeof(WIFI_AP_SSID) <= 33,
               "SoftAP SSID must be 1-32 characters");
#endif

#define CAMERA_XCLK_HZ    20000000
#define CAMERA_QUALITY    20
#define CAMERA_FB_COUNT   2
#define CAMERA_FRAME_SIZE FRAMESIZE_QVGA
#define BENCHMARK_US      10000000LL

#define CAM_PIN_PWDN     -1
#define CAM_PIN_RESET    -1
#define CAM_PIN_XCLK     15
#define CAM_PIN_SIOD     4
#define CAM_PIN_SIOC     5
#define CAM_PIN_D0       11
#define CAM_PIN_D1       9
#define CAM_PIN_D2       8
#define CAM_PIN_D3       10
#define CAM_PIN_D4       12
#define CAM_PIN_D5       18
#define CAM_PIN_D6       17
#define CAM_PIN_D7       16
#define CAM_PIN_VSYNC    6
#define CAM_PIN_HREF     7
#define CAM_PIN_PCLK     13

static const char *TAG = "INACOS";
static EventGroupHandle_t wifi_events;

static esp_err_t init_camera(void)
{
    camera_config_t config = {
        .pin_pwdn = CAM_PIN_PWDN,
        .pin_reset = CAM_PIN_RESET,
        .pin_xclk = CAM_PIN_XCLK,
        .pin_sccb_sda = CAM_PIN_SIOD,
        .pin_sccb_scl = CAM_PIN_SIOC,
        .pin_d0 = CAM_PIN_D0,
        .pin_d1 = CAM_PIN_D1,
        .pin_d2 = CAM_PIN_D2,
        .pin_d3 = CAM_PIN_D3,
        .pin_d4 = CAM_PIN_D4,
        .pin_d5 = CAM_PIN_D5,
        .pin_d6 = CAM_PIN_D6,
        .pin_d7 = CAM_PIN_D7,
        .pin_vsync = CAM_PIN_VSYNC,
        .pin_href = CAM_PIN_HREF,
        .pin_pclk = CAM_PIN_PCLK,
        .xclk_freq_hz = CAMERA_XCLK_HZ,
        .ledc_timer = LEDC_TIMER_0,
        .ledc_channel = LEDC_CHANNEL_0,
        .pixel_format = PIXFORMAT_JPEG,
        .frame_size = CAMERA_FRAME_SIZE,
        .jpeg_quality = CAMERA_QUALITY,
        .fb_count = CAMERA_FB_COUNT,
        .fb_location = CAMERA_FB_IN_PSRAM,
        .grab_mode = CAMERA_GRAB_LATEST
    };

    esp_err_t err = esp_camera_init(&config);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "Camera init failed: %s", esp_err_to_name(err));
        return err;
    }

    sensor_t *sensor = esp_camera_sensor_get();
    if (sensor != NULL) {
        ESP_LOGI(TAG, "Sensor PID: 0x%04X", (unsigned)sensor->id.PID);
        if (sensor->set_vflip) sensor->set_vflip(sensor, 1);
        if (sensor->set_hmirror) sensor->set_hmirror(sensor, 1);
        if (sensor->set_aec2 && sensor->set_aec2(sensor, 0) != 0) {
            ESP_LOGW(TAG, "Could not disable night mode");
        }
    }
    ESP_LOGI(TAG, "Camera initialized, XCLK requested: %d Hz",
             CAMERA_XCLK_HZ);
#ifdef CONFIG_CAMERA_PSRAM_DMA
    ESP_LOGI(TAG, "PSRAM DMA build default: ON");
#else
    ESP_LOGW(TAG, "PSRAM DMA build default: OFF");
#endif
    return ESP_OK;
}

typedef struct {
    uint32_t frames;
    uint32_t failures;
    uint64_t bytes;
    int64_t capture_sum_us;
    int64_t capture_max_us;
    int64_t send_sum_us;
    int64_t send_max_us;
    size_t width;
    size_t height;
} stats_t;

static void report_stats(const stats_t *s, int64_t elapsed_us,
                         bool streaming)
{
    double seconds = elapsed_us / 1000000.0;
    double n = (double)s->frames;
    printf("\n====================================\n");
    printf("    INACOS %s\n",
           streaming ? "STREAM PERFORMANCE" : "CAMERA BENCHMARK");
    printf("====================================\n");
    printf("Duration      : %.2f seconds\n", seconds);
    printf("Resolution    : %u x %u\n",
           (unsigned)s->width, (unsigned)s->height);
    printf("Frames        : %u\n", (unsigned)s->frames);
    printf("Failed frames : %u\n", (unsigned)s->failures);
    printf("%s : %.2f FPS\n", streaming ? "FPS Sent     " : "Camera FPS   ",
           seconds > 0.0 ? n / seconds : 0.0);
    printf("Capture Avg   : %.2f ms\n",
           n > 0.0 ? s->capture_sum_us / n / 1000.0 : 0.0);
    printf("Capture Max   : %.2f ms\n", s->capture_max_us / 1000.0);
    if (streaming) {
        printf("Send Avg      : %.2f ms\n",
               n > 0.0 ? s->send_sum_us / n / 1000.0 : 0.0);
        printf("Send Max      : %.2f ms\n", s->send_max_us / 1000.0);
    }
    printf("Avg JPEG Size : %.2f KB\n",
           n > 0.0 ? s->bytes / n / 1024.0 : 0.0);
    printf("Throughput    : %.2f KB/s\n",
           seconds > 0.0 ? s->bytes / seconds / 1024.0 : 0.0);
    printf("Free PSRAM    : %.2f MB\n",
           heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1048576.0);
    printf("Free Internal : %.2f KB\n",
           heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024.0);
    if (streaming) {
        wifi_ap_record_t ap;
        if (esp_wifi_sta_get_ap_info(&ap) == ESP_OK) {
            printf("WiFi RSSI     : %d dBm\n", (int)ap.rssi);
        }
    }
    printf("====================================\n");
}

static void record_frame(stats_t *s, size_t len, size_t width,
                         size_t height, int64_t capture_us,
                         int64_t send_us)
{
    s->frames++;
    s->bytes += len;
    s->width = width;
    s->height = height;
    s->capture_sum_us += capture_us;
    s->send_sum_us += send_us;
    if (capture_us > s->capture_max_us) s->capture_max_us = capture_us;
    if (send_us > s->send_max_us) s->send_max_us = send_us;
}

static void run_benchmark(void)
{
    stats_t s = {0};
    int64_t start = esp_timer_get_time();
    while (esp_timer_get_time() - start < BENCHMARK_US) {
        int64_t t = esp_timer_get_time();
        camera_fb_t *fb = esp_camera_fb_get();
        int64_t capture_us = esp_timer_get_time() - t;
        if (fb == NULL) {
            s.failures++;
            vTaskDelay(pdMS_TO_TICKS(20));
            continue;
        }
        record_frame(&s, fb->len, fb->width, fb->height, capture_us, 0);
        esp_camera_fb_return(fb);
    }
    report_stats(&s, esp_timer_get_time() - start, false);
}

static void wifi_event_handler(void *arg, esp_event_base_t base,
                               int32_t id, void *data)
{
    (void)arg;
    if (base == WIFI_EVENT && id == WIFI_EVENT_AP_START) {
        ESP_LOGI(TAG, "SoftAP started");
        xEventGroupSetBits(wifi_events, BIT0);
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_AP_STOP) {
        xEventGroupClearBits(wifi_events, BIT0);
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_AP_STACONNECTED) {
        ESP_LOGI(TAG, "Device connected to SoftAP");
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_AP_STADISCONNECTED) {
        ESP_LOGI(TAG, "Device disconnected from SoftAP");
        // Keep the access point and TCP listener running for reconnects.
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
        xEventGroupClearBits(wifi_events, BIT0);
        wifi_event_sta_disconnected_t *ev = data;
        ESP_LOGW(TAG, "WiFi disconnected (reason %d), reconnecting",
                 ev ? (int)ev->reason : -1);
        esp_wifi_connect();
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *ev = data;
        ESP_LOGI(TAG, "Camera IP: " IPSTR, IP2STR(&ev->ip_info.ip));
        printf("TCP receiver address: " IPSTR ":5001\n",
               IP2STR(&ev->ip_info.ip));
        xEventGroupSetBits(wifi_events, BIT0);
    }
}

static bool connect_wifi(void)
{
    esp_err_t err = nvs_flash_init();
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "NVS init failed: %s", esp_err_to_name(err));
        return false; // Do not automatically erase stored data.
    }
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());

#if WIFI_USE_SOFTAP
    esp_netif_t *netif = esp_netif_create_default_wifi_ap();
#else
    esp_netif_t *netif = esp_netif_create_default_wifi_sta();
#endif
    if (netif == NULL) return false;
    wifi_events = xEventGroupCreate();
    if (wifi_events == NULL) return false;

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
    ESP_ERROR_CHECK(esp_event_handler_register(
        WIFI_EVENT, ESP_EVENT_ANY_ID, wifi_event_handler, NULL));
    ESP_ERROR_CHECK(esp_event_handler_register(
        IP_EVENT, IP_EVENT_STA_GOT_IP, wifi_event_handler, NULL));

#if WIFI_USE_SOFTAP
    wifi_config_t ap = {
        .ap = {
            .ssid = WIFI_AP_SSID,
            .ssid_len = sizeof(WIFI_AP_SSID) - 1,
            .password = WIFI_AP_PASSWORD,
            .channel = WIFI_AP_CHANNEL,
            .max_connection = 1,
            .authmode = WIFI_AUTH_WPA2_PSK,
            .ssid_hidden = 0,
            .beacon_interval = 100
        }
    };
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_AP));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_AP, &ap));
    ESP_ERROR_CHECK(esp_wifi_start());
#else
    wifi_config_t sta = {
        .sta = {
            .ssid = WIFI_SSID,
            .password = WIFI_PASSWORD
        }
    };
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &sta));
    ESP_ERROR_CHECK(esp_wifi_start());
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
#endif

    // Wait for AP start or station IP; event handlers remain active.
    while (!(xEventGroupWaitBits(wifi_events, BIT0, pdFALSE, pdTRUE,
                                 pdMS_TO_TICKS(30000)) & BIT0)) {
        ESP_LOGW(TAG, "Waiting for WiFi interface");
    }
#if WIFI_USE_SOFTAP
    esp_netif_ip_info_t ip_info;
    ESP_ERROR_CHECK(esp_netif_get_ip_info(netif, &ip_info));
    printf("\n====================================\n");
    printf(" INACOS TCP V2 - SOFTAP MODE\n");
    printf("====================================\n");
    printf("SSID    : %s\n", WIFI_AP_SSID);
    printf("Channel : %d\n", WIFI_AP_CHANNEL);
    printf("IP      : " IPSTR "\n", IP2STR(&ip_info.ip));
    printf("Port    : %d\n", TCP_PORT);
    printf("TCP receiver address: " IPSTR ":%d\n",
           IP2STR(&ip_info.ip), TCP_PORT);
    printf("====================================\n");
#endif
    return true;
}
// One producer, one TCP client. Never hold a driver framebuffer while sending.
static SemaphoreHandle_t frame_lock;
static uint8_t *latest_jpeg;
static uint8_t *tx_packet;
static size_t latest_len;
static uint32_t latest_seq;
static int64_t latest_ready_us;
static bool latest_valid;

static void capture_task(void *arg)
{
    (void)arg;
    stats_t s = {0};
    unsigned oversized = 0;
    int64_t start = esp_timer_get_time();
    for (;;) {
        int64_t t = esp_timer_get_time();
        camera_fb_t *fb = esp_camera_fb_get();
        int64_t capture_us = esp_timer_get_time() - t;
        if (fb == NULL) {
            s.failures++;
            vTaskDelay(pdMS_TO_TICKS(20));
        } else {
            if (fb->format == PIXFORMAT_JPEG && fb->len > 0 &&
                fb->len <= MAX_JPEG_BYTES) {
                xSemaphoreTake(frame_lock, portMAX_DELAY);
                memcpy(latest_jpeg, fb->buf, fb->len);
                latest_len = fb->len;
                latest_ready_us = esp_timer_get_time();
                ++latest_seq;
                latest_valid = true;
                xSemaphoreGive(frame_lock);
                record_frame(&s, fb->len, fb->width, fb->height, capture_us, 0);
            } else {
                oversized++;
            }
            esp_camera_fb_return(fb);
            // Allow idle task to execute even if capture returns immediately.
            vTaskDelay(1);
        }
        int64_t now = esp_timer_get_time();
        if (now - start >= BENCHMARK_US) {
            printf("\n[CAM] Captured %.2f FPS | frames=%u | failed=%u | rejected=%u"
                   " | capture avg=%.2f ms | internal free=%u KB\n",
                   s.frames * 1000000.0 / (now - start),
                   (unsigned)s.frames, (unsigned)s.failures, oversized,
                   s.frames ? s.capture_sum_us / (1000.0 * s.frames) : 0.0,
                   (unsigned)(heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024));
            memset(&s, 0, sizeof(s));
            oversized = 0;
            start = now;
        }
    }
}

// Wire format: 4 bytes magic INAC + 4 bytes sequence + 4 bytes JPEG length,
// both integers big endian, followed by the JPEG payload.
#define HEADER_BYTES 12
static void put_u32_be(uint8_t *p, uint32_t n)
{
    p[0] = (uint8_t)(n >> 24);
    p[1] = (uint8_t)(n >> 16);
    p[2] = (uint8_t)(n >> 8);
    p[3] = (uint8_t)n;
}

// Nonblocking socket and a total deadline for the entire packet.
// A failed partial send must close the socket to preserve framing.
static bool send_packet(int fd, const uint8_t *p, size_t len)
{
    int64_t deadline = esp_timer_get_time() + SEND_DEADLINE_US;
    while (len > 0) {
        int64_t remaining = deadline - esp_timer_get_time();
        if (remaining <= 0) {
            errno = ETIMEDOUT;
            return false;
        }
        int n = send(fd, p, len, 0);
        if (n > 0) {
            p += n;
            len -= (size_t)n;
            continue;
        }
        if (n == 0) {
            errno = ECONNRESET;
            return false;
        }
        if (errno == EINTR) continue;
        if (errno != EAGAIN && errno != EWOULDBLOCK && errno != ENOMEM) return false;
        fd_set write_set;
        FD_ZERO(&write_set);
        FD_SET(fd, &write_set);
        struct timeval tv = {
            .tv_sec = (long)(remaining / 1000000),
            .tv_usec = (long)(remaining % 1000000)
        };
        int ready = select(fd + 1, NULL, &write_set, NULL, &tv);
        if (ready < 0 && errno == EINTR) continue;
        if (ready <= 0) {
            if (ready == 0) errno = ETIMEDOUT;
            return false;
        }
        // Avoid spinning if lwIP reports writable but has no memory.
        vTaskDelay(1);
    }
    return true;
}

static void serve_client(int fd)
{
    int enabled = 1;
    if (setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &enabled, sizeof(enabled)) != 0)
        ESP_LOGW(TAG, "TCP_NODELAY unavailable: errno=%d", errno);
    int flags = fcntl(fd, F_GETFL, 0);
    if (flags < 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0) {
        ESP_LOGE(TAG, "Could not set nonblocking socket");
        return;
    }

    uint32_t last_seq = 0;
    bool sent_any = false;
    uint32_t frames = 0, skipped = 0;
    uint64_t bytes = 0;
    int64_t send_sum = 0, send_max = 0, age_sum = 0;
    int64_t start = esp_timer_get_time(), last_frame = start;
    ESP_LOGI(TAG, "TCP client connected");
    while (xEventGroupGetBits(wifi_events) & BIT0) {
        size_t len = 0;
        uint32_t seq = 0;
        int64_t ready = 0;
        xSemaphoreTake(frame_lock, portMAX_DELAY);
        if (latest_valid && (!sent_any || latest_seq != last_seq)) {
            len = latest_len;
            seq = latest_seq;
            ready = latest_ready_us;
            memcpy(tx_packet + HEADER_BYTES, latest_jpeg, len);
        }
        xSemaphoreGive(frame_lock);

        if (len == 0) {
            if (esp_timer_get_time() - last_frame > 5000000LL) {
                ESP_LOGW(TAG, "No new camera frame for 5 seconds");
                break;
            }
            vTaskDelay(1);
            continue;
        }

        memcpy(tx_packet, "INAC", 4);
        put_u32_be(tx_packet + 4, seq);
        put_u32_be(tx_packet + 8, (uint32_t)len);
        int64_t t = esp_timer_get_time();
        if (!send_packet(fd, tx_packet, HEADER_BYTES + len)) {
            ESP_LOGW(TAG, "TCP send failed/timeout, errno=%d", errno);
            break;
        }
        int64_t now = esp_timer_get_time();
        int64_t send_us = now - t;
        if (sent_any) skipped += (uint32_t)(seq - last_seq - 1);
        last_seq = seq;
        sent_any = true;
        last_frame = now;
        frames++;
        bytes += len;
        send_sum += send_us;
        age_sum += t - ready;
        if (send_us > send_max) send_max = send_us;

        if (now - start >= BENCHMARK_US) {
            double seconds = (now - start) / 1000000.0;
            // RSSI of the single connected peer; 0 means unavailable.
            int rssi = 0;
#if WIFI_USE_SOFTAP
            wifi_sta_list_t sta_list = {0};
            if (esp_wifi_ap_get_sta_list(&sta_list) == ESP_OK &&
                sta_list.num > 0) {
                rssi = sta_list.sta[0].rssi;
            }
#else
            wifi_ap_record_t ap;
            if (esp_wifi_sta_get_ap_info(&ap) == ESP_OK) {
                rssi = ap.rssi;
            }
#endif
            printf("[TCP] Sent %.2f FPS | frames=%u | skipped=%u | %.2f KB/s"
                   " | send avg=%.2f ms | send max=%.2f ms | queue age avg=%.2f ms"
                   " | RSSI=%d dBm\n",
                   frames / seconds, (unsigned)frames, (unsigned)skipped,
                   bytes / (1024.0 * seconds), send_sum / (1000.0 * frames),
                   send_max / 1000.0, age_sum / (1000.0 * frames), rssi);
            frames = skipped = 0;
            bytes = 0;
            send_sum = send_max = age_sum = 0;
            start = now;
        }
    }
    ESP_LOGI(TAG, "TCP client disconnected");
}

static void tcp_server(void *arg)
{
    (void)arg;
    for (;;) {
        xEventGroupWaitBits(wifi_events, BIT0, pdFALSE, pdTRUE, portMAX_DELAY);
        int listener = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (listener < 0) {
            ESP_LOGE(TAG, "socket failed: errno=%d", errno);
            vTaskDelay(pdMS_TO_TICKS(1000));
            continue;
        }
        int reuse = 1;
        setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
        struct sockaddr_in addr = {
            .sin_family = AF_INET,
            .sin_port = htons(TCP_PORT),
            .sin_addr.s_addr = htonl(INADDR_ANY)
        };
        if (bind(listener, (struct sockaddr *)&addr, sizeof(addr)) != 0 ||
            listen(listener, 1) != 0) {
            ESP_LOGE(TAG, "bind/listen failed: errno=%d", errno);
            close(listener);
            vTaskDelay(pdMS_TO_TICKS(1000));
            continue;
        }
        ESP_LOGI(TAG, "Direct TCP server listening on port %d", TCP_PORT);
        while (xEventGroupGetBits(wifi_events) & BIT0) {
            fd_set set;
            FD_ZERO(&set);
            FD_SET(listener, &set);
            struct timeval tv = {.tv_sec = 1, .tv_usec = 0};
            int ready = select(listener + 1, &set, NULL, NULL, &tv);
            if (ready == 0 || (ready < 0 && errno == EINTR)) continue;
            if (ready < 0) break;
            int fd = accept(listener, NULL, NULL);
            if (fd < 0) break;
            serve_client(fd);
            close(fd);
        }
        close(listener);
        vTaskDelay(pdMS_TO_TICKS(200));
    }
}

/* MQTT test-only receiver: NEVER drives a motor or GPIO. */
#define MQTT_BROKER_URI "mqtt://192.168.4.2:1883"
#define MQTT_CONTROL_TOPIC "inacos/test/control/movement"
#define MQTT_FRESH_US 500000LL
typedef struct {
    int left, right;
    char command[8];
    int64_t received_us;
} motion_test_t;

static portMUX_TYPE motion_mux = portMUX_INITIALIZER_UNLOCKED;
static motion_test_t motion_test = {0, 0, "STOP", 0};

static void motion_reset(void)
{
    const motion_test_t stop = {0, 0, "STOP", 0};
    portENTER_CRITICAL(&motion_mux);
    motion_test = stop;
    portEXIT_CRITICAL(&motion_mux);
}

static void mqtt_test_event(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    (void)arg;
    (void)base;
    esp_mqtt_event_handle_t event = data;
    if (id == MQTT_EVENT_CONNECTED) {
        motion_reset();
        esp_mqtt_client_subscribe(event->client, MQTT_CONTROL_TOPIC, 0);
        ESP_LOGI(TAG, "MQTT connected; subscribing to %s", MQTT_CONTROL_TOPIC);
    } else if (id == MQTT_EVENT_DISCONNECTED || id == MQTT_EVENT_ERROR) {
        motion_reset();
        ESP_LOGW(TAG, "MQTT unavailable; simulated STOP");
    } else if (id == MQTT_EVENT_DATA) {
        if (event->topic_len != sizeof(MQTT_CONTROL_TOPIC)-1 ||
            memcmp(event->topic, MQTT_CONTROL_TOPIC, sizeof(MQTT_CONTROL_TOPIC)-1) != 0 ||
            event->retain || event->current_data_offset != 0 ||
            event->total_data_len != event->data_len ||
            event->data_len <= 0 || event->data_len >= 256) {
            motion_reset();
            return;
        }
        char payload[256];
        memcpy(payload, event->data, event->data_len);
        payload[event->data_len] = '\0';
        cJSON *root = cJSON_ParseWithOpts(payload, NULL, true);
        if (!cJSON_IsObject(root)) {
            cJSON_Delete(root);
            motion_reset();
            return;
        }
        const cJSON *mode = cJSON_GetObjectItemCaseSensitive(root, "mode");
        const cJSON *cmd = cJSON_GetObjectItemCaseSensitive(root, "command");
        const cJSON *l = cJSON_GetObjectItemCaseSensitive(root, "left_speed");
        const cJSON *r = cJSON_GetObjectItemCaseSensitive(root, "right_speed");
        const cJSON *armed = cJSON_GetObjectItemCaseSensitive(root, "armed");
        if (cJSON_IsString(mode) && strcmp(mode->valuestring, "simulation") == 0 &&
            cJSON_IsString(cmd) && cJSON_IsTrue(armed) &&
            cJSON_IsNumber(l) && cJSON_IsNumber(r) &&
            l->valuedouble >= 0 && l->valuedouble <= 100 &&
            r->valuedouble >= 0 && r->valuedouble <= 100 &&
            (strcmp(cmd->valuestring, "LEFT") == 0 ||
             strcmp(cmd->valuestring, "RIGHT") == 0 ||
             strcmp(cmd->valuestring, "FORWARD") == 0)) {
            motion_test_t next = { .left = l->valueint, .right = r->valueint,
                                   .received_us = esp_timer_get_time() };
            snprintf(next.command, sizeof(next.command), "%s", cmd->valuestring);
            portENTER_CRITICAL(&motion_mux);
            motion_test = next;
            portEXIT_CRITICAL(&motion_mux);
        } else {
            motion_reset();
        }
        cJSON_Delete(root);
    }
}

static void motion_monitor(void *arg)
{
    (void)arg;
    motion_test_t previous = {-1, -1, "", 0};
    int64_t last_log = 0;
    while (true) {
        motion_test_t current;
        portENTER_CRITICAL(&motion_mux);
        current = motion_test;
        portEXIT_CRITICAL(&motion_mux);
        int64_t now = esp_timer_get_time();
        if (current.received_us == 0 || now-current.received_us > MQTT_FRESH_US) {
            current = (motion_test_t){0, 0, "STOP", 0};
        }
        if (strcmp(current.command, previous.command) != 0 ||
            now-last_log >= 1000000LL ||
            ((current.left != previous.left || current.right != previous.right) &&
             now-last_log >= 200000LL)) {
            printf("[MQTT SIM] %s | L=%d%% | R=%d%% | MOTOR DISABLED\n",
                   current.command, current.left, current.right);
            previous = current;
            last_log = now;
        }
        vTaskDelay(pdMS_TO_TICKS(50));
    }
}

static void mqtt_test_start(void)
{
    if (xTaskCreate(motion_monitor, "motion_test", 4096, NULL, 3, NULL) != pdPASS) {
        ESP_LOGE(TAG, "Unable to start simulated monitor");
        return;
    }
    const esp_mqtt_client_config_t config = {
        .broker.address.uri = MQTT_BROKER_URI,
        .credentials.client_id = "inacos-esp32-test",
        .session.keepalive = 10,
        .network.reconnect_timeout_ms = 2000,
    };
    esp_mqtt_client_handle_t client = esp_mqtt_client_init(&config);
    if (!client) {
        ESP_LOGE(TAG, "MQTT init failed");
        return;
    }
    esp_err_t err = esp_mqtt_client_register_event(client, ESP_EVENT_ANY_ID,
                                                     mqtt_test_event, NULL);
    if (err == ESP_OK) err = esp_mqtt_client_start(client);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "MQTT start failed: %s", esp_err_to_name(err));
        esp_mqtt_client_destroy(client);
    }
}

void app_main(void)
{
    printf("\nINACOS | ESP32-S3 + OV5640 | DIRECT TCP + MQTT TEST\n");
    if (!esp_psram_is_initialized()) {
        ESP_LOGE(TAG, "PSRAM not initialized; check settings");
        return;
    }
    printf("PSRAM detected: %.2f MB\n", esp_psram_get_size() / 1048576.0);
    if (init_camera() != ESP_OK) return;
    vTaskDelay(pdMS_TO_TICKS(2000));
    for (int i = 0; i < 4; ++i) {
        camera_fb_t *fb = esp_camera_fb_get();
        if (fb != NULL) esp_camera_fb_return(fb);
    }
    if (!STREAM_MODE) {
        while (true) run_benchmark();
    }
    if (!connect_wifi()) return;
    frame_lock = xSemaphoreCreateMutex();
    latest_jpeg = heap_caps_malloc(MAX_JPEG_BYTES, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    tx_packet = heap_caps_malloc(MAX_JPEG_BYTES + HEADER_BYTES, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!frame_lock || !latest_jpeg || !tx_packet) {
        ESP_LOGE(TAG, "Could not allocate transfer buffers");
        if (frame_lock) vSemaphoreDelete(frame_lock);
        free(latest_jpeg);
        free(tx_packet);
        return;
    }
    // Camera task on core 1; TCP task on core 0 with its own stack.
    if (xTaskCreatePinnedToCore(capture_task, "capture", 6144, NULL, 5, NULL, 1) != pdPASS) {
        ESP_LOGE(TAG, "Could not create camera task");
        vSemaphoreDelete(frame_lock);
        free(latest_jpeg);
        free(tx_packet);
        return;
    }
    if (xTaskCreatePinnedToCore(tcp_server, "tcp_server", 8192, NULL, 5, NULL, 0) != pdPASS) {
        ESP_LOGE(TAG, "Could not create TCP task; capture benchmark remains active");
    }
    mqtt_test_start();
}
