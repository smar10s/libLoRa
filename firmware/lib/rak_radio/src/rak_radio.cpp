#include "rak_radio.h"
#include <SPI.h>
#include <stdio.h>
#include <stdlib.h>

#include "mbed.h"
#include "rtos.h"

using namespace std::chrono_literals;
using namespace std::chrono;

// --- Forward declarations for radio callbacks ---
static void OnTxDone(void);
static void OnTxTimeout(void);
static void OnRxDone(uint8_t *payload, uint16_t size, int16_t rssi, int8_t snr);
static void OnRxTimeout(void);
static void OnRxError(void);
static void arm_rx_sentinel(void);

// --- Public globals (extern in header) ---
uint8_t  TxdBuffer[PAYLOAD_MAX_LEN];
uint32_t rf_frequency          = 915000000;
int8_t   tx_output_power       = 22;
uint8_t  lora_bandwidth        = 0;
uint8_t  lora_spreading_factor = 7;
uint8_t  lora_codingrate       = 1;
uint16_t lora_preamble_len     = PREAMBLE_LENGTH;
uint8_t  lora_sync_word        = SYNC_WORD_PRIVATE;
uint8_t  payload_len           = 32;
bool     crc_on                = true;
bool     tx_in_flight          = false;
bool     config_pending        = false;

// --- Private state ---
static RadioEvents_t RadioEvents;
static uint8_t       RcvBuffer[256];
static String        serial_cmd = "";
static bool          radio_configured = false;
static uint32_t      timeout_count    = 0;
static bool          ldro_forced      = false;

static const char       *_banner      = "RAK";
static rak_cmd_hook_t    _cmd_hook    = NULL;
static rak_status_hook_t _status_hook = NULL;
static mbed::Timer       rx_clock;

// The SX126x raises a short preamble to twelve at SF5/6.
static uint16_t effective_preamble_len(void)
{
  if (lora_spreading_factor <= 6 && lora_preamble_len < 12) return 12;
  return lora_preamble_len;
}

// The LoRa sync byte maps two nibbles into the SX126x sync register.  Each
// register byte carries one nibble in its high half and 0x4 in its low half,
// so private 0x12 becomes the reset value 0x1424 and Meshtastic 0x2B becomes
// 0x24B4.
static uint16_t sync_register(uint8_t sync)
{
  uint16_t hi = ((uint16_t)(sync & 0xF0)) | 0x04;
  uint16_t lo = ((uint16_t)(sync & 0x0F) << 4) | 0x04;
  return (uint16_t)((hi << 8) | lo);
}

static uint64_t device_time_us(void)
{
  return (uint64_t)rx_clock.elapsed_time().count();
}

// --- Hook setters ---
void rak_set_cmd_hook(rak_cmd_hook_t hook)    { _cmd_hook = hook; }
void rak_set_status_hook(rak_status_hook_t hook) { _status_hook = hook; }

// --- Radio configuration ---
void apply_rx_config(void)
{
  if (!radio_configured) return;
  Radio.Standby();
  Radio.SetChannel(rf_frequency);
  Radio.SetRxConfig(MODEM_LORA, lora_bandwidth, lora_spreading_factor,
                    lora_codingrate, 0, effective_preamble_len(),
                    0, false,
                    0, crc_on, 0, 0, false, true);
  Radio.SetCustomSyncWord(sync_register(lora_sync_word));
  arm_rx_sentinel();
  Radio.Rx(RX_TIMEOUT_VALUE);
}

void apply_tx_config(void)
{
  if (!radio_configured) return;
  Radio.Standby();
  Radio.SetChannel(rf_frequency);
  Radio.SetTxConfig(MODEM_LORA, tx_output_power, 0, lora_bandwidth,
                    lora_spreading_factor, lora_codingrate,
                    effective_preamble_len(), false,
                    crc_on, 0, 0, false, TX_TIMEOUT_VALUE);
  Radio.SetCustomSyncWord(sync_register(lora_sync_word));
}

static bool parse_number(const String &text, unsigned long *value)
{
  if (text.length() == 0) return false;
  char *end = NULL;
  unsigned long v = strtoul(text.c_str(), &end, 0);
  if (end == text.c_str() || *end != '\0') return false;
  *value = v;
  return true;
}

// --- Serial command handler ---
static void handle_command(const String &cmd)
{
  String c = cmd;
  c.trim();
  c.toUpperCase();
  if (c.length() == 0) return;

  if (c == "TX")
  {
    apply_tx_config();
    tx_in_flight = true;
    Radio.Send(TxdBuffer, payload_len);
    Serial.print("OK TX len="); Serial.println(payload_len);
  }
  else if (c.startsWith("CW="))
  {
    // Unmodulated carrier at the current frequency and power.  It comes
    // from the same oscillator as a packet, so it measures the carrier
    // offset without any LoRa demodulation.  Ends with TXTIMEOUT.
    int v = c.substring(3).toInt();
    if (v >= 1 && v <= 60)
    {
      Radio.Standby();
      tx_in_flight = true;
      Radio.SetTxContinuousWave(rf_frequency, tx_output_power, (uint16_t)v);
      Serial.print("OK CW="); Serial.println(v);
    }
    else { Serial.println("ERR invalid CW seconds (1-60)"); }
  }
  else if (c.startsWith("SF="))
  {
    int v = c.substring(3).toInt();
    if (v >= 5 && v <= 12)
    {
      lora_spreading_factor = v;
      Serial.print("OK SF="); Serial.println(v);
      config_pending = true;
    }
    else { Serial.println("ERR invalid SF (5-12)"); }
  }
  else if (c.startsWith("BW="))
  {
    int v = c.substring(3).toInt();
    if (v >= 0 && v <= 2)
    {
      lora_bandwidth = v;
      Serial.print("OK BW="); Serial.println(v);
      config_pending = true;
    }
    else { Serial.println("ERR invalid BW (0-2)"); }
  }
  else if (c.startsWith("CR="))
  {
    int v = c.substring(3).toInt();
    if (v >= 1 && v <= 4)
    {
      lora_codingrate = v;
      Serial.print("OK CR="); Serial.println(v);
      config_pending = true;
    }
    else { Serial.println("ERR invalid CR (1-4)"); }
  }
  else if (c.startsWith("PRE="))
  {
    unsigned long v = 0;
    if (parse_number(c.substring(4), &v) && v >= 1 && v <= 65535)
    {
      lora_preamble_len = (uint16_t)v;
      Serial.print("OK PRE="); Serial.print(lora_preamble_len);
      Serial.print(" PRE_EFF="); Serial.println(effective_preamble_len());
      config_pending = true;
    }
    else { Serial.println("ERR invalid preamble (1-65535)"); }
  }
  else if (c.startsWith("SYNC="))
  {
    unsigned long v = 0;
    if (parse_number(c.substring(5), &v) && v <= 0xFF)
    {
      lora_sync_word = (uint8_t)v;
      Serial.printf("OK SYNC=0x%02X\n", lora_sync_word);
      config_pending = true;
    }
    else { Serial.println("ERR invalid sync word (0x00-0xFF)"); }
  }
  else if (c.startsWith("FREQ="))
  {
    uint32_t v = c.substring(5).toInt();
    if (v > 0)
    {
      rf_frequency = v;
      Serial.print("OK FREQ="); Serial.println(v);
      config_pending = true;
    }
    else { Serial.println("ERR invalid frequency"); }
  }
  else if (c.startsWith("PWR="))
  {
    int v = c.substring(4).toInt();
    if (v >= -9 && v <= 22)
    {
      tx_output_power = v;
      Serial.print("OK PWR="); Serial.println(v);
      config_pending = true;
    }
    else { Serial.println("ERR invalid power (-9 to 22)"); }
  }
  else if (c.startsWith("CRC="))
  {
    int v = c.substring(4).toInt();
    if (v == 0 || v == 1)
    {
      crc_on = (v == 1);
      Serial.print("OK CRC="); Serial.println(v);
      config_pending = true;
    }
    else { Serial.println("ERR invalid CRC (0-1)"); }
  }
  else if (c.startsWith("PAYLOAD="))
  {
    String hex = c.substring(8);
    hex.trim();
    if (hex.length() % 2 != 0) { Serial.println("ERR hex string must be even length"); return; }
    size_t len = hex.length() / 2;
    if (len > PAYLOAD_MAX_LEN) { Serial.println("ERR payload too long"); return; }
    for (size_t i = 0; i < len; i++)
    {
      TxdBuffer[i] = (uint8_t)strtol(hex.substring(i * 2, i * 2 + 2).c_str(), NULL, 16);
    }
    payload_len = len;
    Serial.print("OK PAYLOAD len="); Serial.println(len);
  }
  else if (c.startsWith("LDRO="))
  {
    // Diagnostic only.  The spec rule (LDRO when a symbol exceeds 16 ms)
    // is the default; this can only add LDRO where the rule leaves it off.
    int v = c.substring(5).toInt();
    if (v == 0 || v == 1)
    {
      ldro_forced = (v == 1);
      Radio.EnforceLowDRopt(ldro_forced);
      Serial.print("OK LDRO="); Serial.println(v);
      config_pending = true;
    }
    else { Serial.println("ERR invalid LDRO (0-1)"); }
  }
  else if (c == "STATUS")
  {
    Serial.print("SF="); Serial.print(lora_spreading_factor);
    Serial.print(" BW="); Serial.print(lora_bandwidth);
    Serial.print(" CR="); Serial.print(lora_codingrate);
    Serial.print(" CRC="); Serial.print(crc_on ? 1 : 0);
    Serial.print(" FREQ="); Serial.print(rf_frequency);
    Serial.print(" PWR="); Serial.print(tx_output_power);
    Serial.print(" PAYLOAD_LEN="); Serial.print(payload_len);
    Serial.print(" PRE="); Serial.print(lora_preamble_len);
    Serial.print(" PRE_EFF="); Serial.print(effective_preamble_len());
    Serial.printf(" SYNC=0x%02X", lora_sync_word);
    Serial.print(" T_US="); Serial.print((unsigned long long)device_time_us());
    Serial.print(" TX="); Serial.print(tx_in_flight ? "ON" : "OFF");
    Serial.print(" LDRO_FORCED="); Serial.print(ldro_forced ? 1 : 0);
    if (_status_hook) _status_hook();
    Serial.println();
  }
  else if (c == "IDENT")
  {
    Serial.print("IDENT "); Serial.println(_banner);
  }
  else
  {
    // Offer to the sketch's command hook first.
    if (_cmd_hook && _cmd_hook(c)) return;
    Serial.print("ERR unknown: "); Serial.println(c);
  }
}

// --- Radio callbacks ---
static void OnTxDone(void)
{
  tx_in_flight = false;
  if (config_pending)
  {
    config_pending = false;
    apply_rx_config();
  }
  else
  {
    apply_rx_config();
  }
  Serial.println("TXDONE");
}

static void OnTxTimeout(void)
{
  tx_in_flight = false;
  apply_rx_config();
  Serial.println("TXTIMEOUT");
}

static void OnRxDone(uint8_t *payload, uint16_t size, int16_t rssi, int8_t snr)
{
  uint64_t t_us = device_time_us();
  Serial.print("RX ");
  Serial.print(size);
  Serial.print(" ");
  Serial.print(rssi);
  Serial.print(" ");
  Serial.print(snr);
  Serial.print(" ");
  Serial.print((unsigned long long)t_us);
  Serial.print(" ");
  for (int i = 0; i < size; i++)
  {
    Serial.printf("%02X", payload[i]);
  }
  Serial.println();
  arm_rx_sentinel();
  Radio.Rx(RX_TIMEOUT_VALUE);
}

static void OnRxTimeout(void)
{
  timeout_count++;
  Serial.print("TIMEOUT ");
  Serial.println(timeout_count);
  Radio.Rx(RX_TIMEOUT_VALUE);
}

// The radio driver reports CRC and header failures through one callback.
// A sentinel fill tells them apart: a CRC failure overwrites the buffer
// with the received bytes, but a header failure leaves it alone.
extern uint8_t RadioRxPayload[255];
extern PacketStatus_t RadioPktStatus;
static const uint8_t RX_SENTINEL = 0xA5;

static void arm_rx_sentinel(void)
{
  memset(RadioRxPayload, RX_SENTINEL, sizeof(RadioRxPayload));
}

static void OnRxError(void)
{
  uint64_t t_us = device_time_us();
  bool header_error = true;
  for (size_t i = 0; i < sizeof(RadioRxPayload); i++)
  {
    if (RadioRxPayload[i] != RX_SENTINEL) { header_error = false; break; }
  }
  if (header_error)
  {
    Serial.print("RXERR HDR ");
    Serial.println((unsigned long long)t_us);
  }
  else
  {
    // Print the corrupted payload so the host can locate the bad bytes.
    uint8_t size = 0, offset = 0;
    SX126xGetRxBufferStatus(&size, &offset);
    Serial.print("RXERR CRC ");
    Serial.print(size);
    Serial.print(" ");
    Serial.print(RadioPktStatus.Params.LoRa.RssiPkt);
    Serial.print(" ");
    Serial.print(RadioPktStatus.Params.LoRa.SnrPkt);
    Serial.print(" ");
    Serial.print((unsigned long long)t_us);
    Serial.print(" ");
    for (int i = 0; i < size; i++)
    {
      Serial.printf("%02X", RadioRxPayload[i]);
    }
    Serial.println();
  }
  arm_rx_sentinel();
  Radio.Rx(RX_TIMEOUT_VALUE);
}

// --- Public API ---
void rak_radio_setup(const char *banner)
{
  _banner = banner;

  time_t timeout = millis();
  Serial.begin(115200);
  while (!Serial)
  {
    if ((millis() - timeout) < 5000) { delay(100); }
    else { break; }
  }

  rx_clock.start();
  lora_rak11300_init();

  RadioEvents.TxDone    = OnTxDone;
  RadioEvents.RxDone    = OnRxDone;
  RadioEvents.TxTimeout = OnTxTimeout;
  RadioEvents.RxTimeout = OnRxTimeout;
  RadioEvents.RxError   = OnRxError;
  RadioEvents.CadDone   = NULL;

  Radio.Init(&RadioEvents);
  radio_configured = true;

  // Default payload: sequential 00..1F (32 bytes).
  for (uint8_t i = 0; i < PAYLOAD_MAX_LEN; i++)
  {
    TxdBuffer[i] = (uint8_t)(i & 0xFF);
  }
  payload_len = 32;

  apply_rx_config();

  Serial.print("READY "); Serial.println(_banner);
  Serial.print("SF="); Serial.print(lora_spreading_factor);
  Serial.print(" BW="); Serial.print(lora_bandwidth);
  Serial.print(" CR="); Serial.print(lora_codingrate);
  Serial.print(" CRC="); Serial.println(crc_on ? 1 : 0);
}

void rak_radio_loop()
{
  if (config_pending && !tx_in_flight)
  {
    config_pending = false;
    apply_rx_config();
  }

  while (Serial.available())
  {
    char c = Serial.read();
    if (c == '\n' || c == '\r')
    {
      if (serial_cmd.length() > 0)
      {
        handle_command(serial_cmd);
        serial_cmd = "";
      }
    }
    else
    {
      serial_cmd += c;
    }
  }
}
