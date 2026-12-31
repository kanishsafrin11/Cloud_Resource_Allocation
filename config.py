import os

class Config:
    SECRET_KEY = os.environ.get(
        "SECRET_KEY",
        "cloud-resource-management-key"
    )

    DATABASE = "cloud_resources.db"
    DEBUG = True

    CPU_THRESHOLD = 80
    MEMORY_THRESHOLD = 80

    MAX_SERVERS = 10
    MIN_SERVERS = 2
