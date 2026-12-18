"""python -m llmgw"""

from __future__ import annotations

import uvicorn

from llmgw.app import create_app
from llmgw.config import Settings
from llmgw.logs import setup_logging


def main() -> None:
    settings = Settings()
    setup_logging(settings.log_level, settings.log_json)
    # log_config=None keeps our JSON handler instead of uvicorn's own
    uvicorn.run(
        create_app(settings),
        host=settings.host,
        port=settings.port,
        log_config=None,
        proxy_headers=True,
    )


if __name__ == "__main__":
    main()
