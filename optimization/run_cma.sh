#!/bin/bash

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

echo -e "${BLUE}============================================${NC}"
echo -e "${BLUE}CMA-ES Molecular Optimization Pipeline${NC}"
echo -e "${BLUE}============================================${NC}"

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
UNIDOCK_DIR="/path/to/unidock"
LOG_DIR="${SCRIPT_DIR}/logs"

mkdir -p "${LOG_DIR}"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
UNIDOCK_LOG="${LOG_DIR}/unidock_server_${TIMESTAMP}.log"
OPTIMIZATION_LOG="${LOG_DIR}/cma_optimization_${TIMESTAMP}.log"

echo -e "${YELLOW}Logs will be saved to: ${LOG_DIR}${NC}"
echo ""

cleanup() {
    echo -e "\n${YELLOW}Cleaning up...${NC}"

    if [ ! -z "$UNIDOCK_PID" ]; then
        echo -e "${YELLOW}Stopping Uni-Dock server (PID: $UNIDOCK_PID)...${NC}"
        kill $UNIDOCK_PID 2>/dev/null || true
        wait $UNIDOCK_PID 2>/dev/null || true
        echo -e "${GREEN}Uni-Dock server stopped${NC}"
    fi

    echo -e "${GREEN}Cleanup complete${NC}"
}

trap cleanup EXIT INT TERM

echo -e "${BLUE}Step 1: Checking Uni-Dock ZMQ Server${NC}"

EXISTING_SERVER_PID=$(ps aux | grep "[p]ython.*unidock_zmq_server" | awk '{print $2}' | head -1)

if [ ! -z "$EXISTING_SERVER_PID" ]; then
    echo -e "${YELLOW}⚠ Uni-Dock server already running (PID: ${EXISTING_SERVER_PID})${NC}"
    echo -e "${GREEN}✓ Using existing server${NC}"
    UNIDOCK_PID=""
else
    echo -e "${YELLOW}Starting new Uni-Dock server...${NC}"
    echo -e "${YELLOW}Activating unidock_env conda environment...${NC}"

    cd "${UNIDOCK_DIR}"

    nohup python -u unidock_zmq_server.py > "${UNIDOCK_LOG}" 2>&1 &
    UNIDOCK_PID=$!

    echo -e "${GREEN}✓ Uni-Dock server started (PID: ${UNIDOCK_PID})${NC}"
    echo -e "${YELLOW}  Log file: ${UNIDOCK_LOG}${NC}"

    echo -e "${YELLOW}Waiting for Uni-Dock server to initialize...${NC}"
    sleep 3

    if ps -p $UNIDOCK_PID > /dev/null; then
        echo -e "${GREEN}✓ Uni-Dock server is running${NC}"

        if grep -q "listening on port" "${UNIDOCK_LOG}" 2>/dev/null; then
            echo -e "${GREEN}✓ Uni-Dock server is ready and listening${NC}"
        else
            echo -e "${YELLOW}⚠ Server started but waiting for ready signal...${NC}"
            sleep 2
        fi
    else
        echo -e "${RED}✗ Failed to start Uni-Dock server${NC}"
        echo -e "${RED}Check log file: ${UNIDOCK_LOG}${NC}"
        exit 1
    fi
fi

echo ""

echo -e "${BLUE}Step 2: Running CMA-ES Optimization${NC}"
echo -e "${YELLOW}Activating lf_cfm_cma conda environment...${NC}"

cd "${SCRIPT_DIR}"

echo -e "${GREEN}✓ Starting molecular generation and optimization...${NC}"
echo -e "${YELLOW}  Log file: ${OPTIMIZATION_LOG}${NC}"
echo -e "${YELLOW}  This may take a while (50 generations × 100 molecules)...${NC}"
echo ""

python test_sampling_optimize_fromNoise.py 2>&1 | tee "${OPTIMIZATION_LOG}"

if [ ${PIPESTATUS[0]} -eq 0 ]; then
    echo ""
    echo -e "${GREEN}============================================${NC}"
    echo -e "${GREEN}✓ Optimization completed successfully!${NC}"
    echo -e "${GREEN}============================================${NC}"
    echo -e "${YELLOW}Results saved to: ./test_direct_sampling/${NC}"
    echo -e "${YELLOW}Optimization log: ${OPTIMIZATION_LOG}${NC}"
    echo -e "${YELLOW}Uni-Dock log: ${UNIDOCK_LOG}${NC}"
else
    echo ""
    echo -e "${RED}============================================${NC}"
    echo -e "${RED}✗ Optimization failed${NC}"
    echo -e "${RED}============================================${NC}"
    echo -e "${YELLOW}Check log file: ${OPTIMIZATION_LOG}${NC}"
    exit 1
fi

echo ""
echo -e "${BLUE}All done!${NC}"
