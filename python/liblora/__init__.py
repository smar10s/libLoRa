"""libLoRa — Python reference encoder/decoder for the SX1262 LoRa PHY.

Import submodules directly (``from liblora.acquire import demodulate``); this
package intentionally re-exports nothing, so the public surface is each
module's ``__all__``.  ``liblora.demod`` (the symbol-to-payload PHY core),
``liblora.acquire`` (preamble/CFO/SFO acquisition and the top-level search) and
``liblora.mod`` are the readable reference and oracle.  ``liblora.hw.pluto``
/ ``liblora.hw.tx`` (Pluto capture/TX) and ``liblora.hw.rak`` /
``liblora.hw.interop`` (RAK serial + hardware interop trials) require optional
hardware dependencies and are capture/interop plumbing, not PHY API.  The C
library's public header is the real cross-language contract.
"""
