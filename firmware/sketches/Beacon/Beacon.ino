// Beacon firmware: auto-transmits at a configurable interval with a
// wrapping sequence counter.  Useful for range testing, sniffer work,
// and any scenario where the RAK should TX without a host.
//
// Extra serial commands (on top of the shared set):
//   BEACON=<ms>  — set interval (min 100) and activate
//   STOP         — deactivate beacon
//
// Boot default: beacon active, 2000 ms interval.
#include <rak_radio.h>

static uint32_t beacon_interval_ms = 2000;
static bool     beacon_active      = true;
static uint32_t beacon_seq         = 0;
static uint32_t last_beacon_ms     = 0;

// --- Command hook: handles BEACON= and STOP ---
static bool cmd_hook(const String &cmd)
{
  if (cmd.startsWith("BEACON="))
  {
    uint32_t v = (uint32_t)cmd.substring(7).toInt();
    if (v >= 100)
    {
      beacon_interval_ms = v;
      beacon_active = true;
      last_beacon_ms = millis();
      Serial.print("OK BEACON="); Serial.print(v);
      Serial.println("ms");
    }
    else { Serial.println("ERR interval >= 100 ms"); }
    return true;
  }
  if (cmd == "STOP")
  {
    beacon_active = false;
    Serial.println("OK STOP");
    return true;
  }
  return false;
}

// --- Status hook: appends beacon state to STATUS output ---
static void status_hook()
{
  Serial.print(" BEACON=");
  Serial.print(beacon_active ? (int)beacon_interval_ms : 0);
  Serial.print("ms SEQ=");
  Serial.print(beacon_seq);
}

void setup()
{
  rak_set_cmd_hook(cmd_hook);
  rak_set_status_hook(status_hook);
  rak_radio_setup("BEACON2");
  last_beacon_ms = millis();
}

void loop()
{
  rak_radio_loop();

  // Beacon timer: fire a TX at the configured interval.
  if (beacon_active && !tx_in_flight)
  {
    uint32_t now = millis();
    if ((now - last_beacon_ms) >= beacon_interval_ms)
    {
      last_beacon_ms = now;
      // Stamp the 32-bit sequence counter big-endian into bytes 0-3.
      TxdBuffer[0] = (uint8_t)(beacon_seq >> 24);
      TxdBuffer[1] = (uint8_t)(beacon_seq >> 16);
      TxdBuffer[2] = (uint8_t)(beacon_seq >> 8);
      TxdBuffer[3] = (uint8_t)(beacon_seq);
      // Fill the rest with 0xAA so gaps are visible in hex dumps.
      for (uint8_t i = 4; i < payload_len; i++)
        TxdBuffer[i] = 0xAA;

      apply_tx_config();
      tx_in_flight = true;
      Radio.Send(TxdBuffer, payload_len);
      Serial.print("BEACON seq="); Serial.println(beacon_seq);
      beacon_seq++;
    }
  }
}
