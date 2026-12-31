import psutil
from database.db import get_connection

def collect_resources():
    cpu = psutil.cpu_percent(interval=1)
    memory = psutil.virtual_memory().percent
    network = psutil.net_io_counters().bytes_sent

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO resource_metrics
        (cpu_usage, memory_usage, network_usage)
        VALUES (?, ?, ?)
    """, (cpu, memory, network))

    conn.commit()
    conn.close()

    return {
        "cpu": cpu,
        "memory": memory,
        "network": network
    }