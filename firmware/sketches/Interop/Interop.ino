// Interop firmware: boots inert in RX mode.  All TX is commanded
// explicitly over serial (TX, PAYLOAD=, etc.).  No auto-beacon.
// Used by the hardware interop test gate.
#include <rak_radio.h>

void setup() { rak_radio_setup("INTEROP2"); }
void loop()  { rak_radio_loop(); }
