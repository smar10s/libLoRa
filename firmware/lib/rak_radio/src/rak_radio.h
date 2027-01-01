#pragma once
#include <Arduino.h>
#include "LoRaWan-Arduino.h"

#define PREAMBLE_LENGTH   8
#define SYNC_WORD_PRIVATE 0x12
/* The radio aborts a TX that outlives this, mid-air.  It must exceed the
 * longest packet (SF12/BW125/CR4/255 B, ~14 s); test_rak.py checks it. */
#define TX_TIMEOUT_VALUE  30000
#define RX_TIMEOUT_VALUE  0
#define PAYLOAD_MAX_LEN   255

extern uint8_t  TxdBuffer[PAYLOAD_MAX_LEN];
extern uint32_t rf_frequency;
extern int8_t   tx_output_power;
extern uint8_t  lora_bandwidth;
extern uint8_t  lora_spreading_factor;
extern uint8_t  lora_codingrate;
extern uint16_t lora_preamble_len;
extern uint8_t  lora_sync_word;
extern uint8_t  payload_len;
extern bool     crc_on;
extern bool     tx_in_flight;
extern bool     config_pending;

typedef bool (*rak_cmd_hook_t)(const String &cmd);
void rak_set_cmd_hook(rak_cmd_hook_t hook);

typedef void (*rak_status_hook_t)();
void rak_set_status_hook(rak_status_hook_t hook);

void rak_radio_setup(const char *banner);
void rak_radio_loop();

void apply_rx_config();
void apply_tx_config();
