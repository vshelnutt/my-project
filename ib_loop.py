"""Event-loop setup required by ib_insync on this interpreter.

ib_insync drives the IBKR socket with asyncio. Creating the loop explicitly
and allowing it to be re-entered avoids "no current event loop" and
"event loop is already running" failures when the scanner connects.
"""

import asyncio

import nest_asyncio


def ensure_event_loop() -> asyncio.AbstractEventLoop:
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    else:
        if loop.is_closed():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
    nest_asyncio.apply(loop)
    return loop
