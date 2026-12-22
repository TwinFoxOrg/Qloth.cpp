"""`mlx_lm.server` with the compressed Gemma 4 KV cache. Takes the same arguments."""

import logging
import os

from mlx_lm import server

from .keqv import enable_keqv


def main():
    stock_load = server.load

    def load(*args, **kwargs):
        loaded = stock_load(*args, **kwargs)
        try:
            n_layers = enable_keqv(loaded[0])
            logging.info("k_eq_v KV compression: on (%d global layers, -37.5%%)", n_layers)
        except ValueError as e:
            logging.warning("k_eq_v KV compression: off (%s)", e)
        return loaded

    if os.environ.get("QLOTH_KEQV", "1") != "0":
        server.load = load
    server.main()


if __name__ == "__main__":
    main()
