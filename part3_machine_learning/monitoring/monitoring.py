import logging

logging.basicConfig(
    level=logging.INFO
)

logger = logging.getLogger(__name__)

baseline_mae = 420
current_mae = 650

if current_mae > baseline_mae * 1.25:

    status = "ALERT"

    logger.warning(
        "Prediction drift detected"
    )

else:

    status = "PASS"

    logger.info(
        "Model operating normally"
    )

print(
    f"Monitoring Status: {status}"
)