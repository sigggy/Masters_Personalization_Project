#!/bin/bash

# Number of workers — change this if needed
NUM_WORKERS=4

echo "=============================="
echo "     GPU WORKER STATUS"
echo "=============================="
echo ""

for i in $(seq 0 $((NUM_WORKERS-1))); do
    SERVICE="gpu-model-worker-$i.service"

    echo "--------------------------------------------"
    echo " Worker $i  |  Service: $SERVICE"
    echo "--------------------------------------------"

    # Condensed systemd status line
    STATUS=$(systemctl is-active $SERVICE)
    echo "Status: $STATUS"

    ACTIVE_SINCE=$(systemctl show -pActiveEnterTimestamp $SERVICE | cut -d= -f2)
    echo "Active Since: $ACTIVE_SINCE"
    echo ""

    echo "----- Last 10 Log Lines -----"
    journalctl -u $SERVICE -n 5 --no-pager
    echo ""

done

