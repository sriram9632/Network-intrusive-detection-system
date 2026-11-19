
import sys
import subprocess
from pathlib import Path
from datetime import datetime
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

PCAP_PATH = ROOT / "data" / "processed" / "live_capture.pcap"
FLOW_PATH = ROOT / "data" / "processed" / "browsing_flows.csv"
PREDICTIONS_PATH = ROOT / "data" / "processed" / "live_predictions.csv"
HISTORY_PATH = ROOT / "data" / "processed" / "detection_history.csv"

PREDICT_SCRIPT = ROOT / "src" / "predict_live.py"

INTERFACE = "en0"
CAPTURE_SECONDS = 30


def main():
    PCAP_PATH.parent.mkdir(parents=True, exist_ok=True)

    # 1. Capture network packets
    print(f"Capturing traffic on {INTERFACE} for {CAPTURE_SECONDS} seconds...")

    capture_command = [
        "sudo", "-n", "tcpdump",
        "-i", INTERFACE,
        "-nn",
        "-s", "0",
        "-w", str(PCAP_PATH),
        "-G", str(CAPTURE_SECONDS),
        "-W", "1"
    ]

    subprocess.run(capture_command, check=True)

    print("Packet capture completed.")

    # 2. Extract network flows
    print("Extracting network flows...")

    extract_code = f"""
from cicflowmeter.sniffer import create_sniffer

sniffer, session = create_sniffer(
    input_file={str(PCAP_PATH)!r},
    input_interface=None,
    output_mode="csv",
    output={str(FLOW_PATH)!r},
    input_directory=None,
    fields=None,
    verbose=False,
)

try:
    sniffer.start()
    sniffer.join()
finally:
    if hasattr(session, "_gc_stop"):
        session._gc_stop.set()
        session._gc_thread.join(timeout=2.0)

    sniffer.join()
    session.flush_flows()

print("Flow extraction completed.")
"""

    subprocess.run(
        [sys.executable, "-c", extract_code],
        cwd=ROOT,
        check=True
    )

    # 3. Run ML predictions
    print("Running DDoS predictions...")

    subprocess.run(
        [sys.executable, str(PREDICT_SCRIPT)],
        cwd=ROOT,
        check=True
    )

    # 4. Read prediction results
    if not PREDICTIONS_PATH.exists():
        raise FileNotFoundError("Live predictions file was not generated.")

    predictions = pd.read_csv(PREDICTIONS_PATH)

    total_flows = len(predictions)
    ddos_count = (predictions["Prediction"] == "DDoS").sum()
    benign_count = (predictions["Prediction"] == "BENIGN").sum()

    # 5. Save detection history
    capture_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    history_record = pd.DataFrame([{
        "capture_time": capture_time,
        "total_flows": total_flows,
        "ddos_detected": int(ddos_count),
        "benign_flows": int(benign_count)
    }])

    history_record.to_csv(
        HISTORY_PATH,
        mode="a",
        header=not HISTORY_PATH.exists(),
        index=False
    )

    # 6. Display final summary
    print("\nLIVE DETECTION SUMMARY")
    print("----------------------")
    print(f"Capture time: {capture_time}")
    print(f"Total flows: {total_flows}")
    print(f"DDoS detected: {ddos_count}")
    print(f"Benign flows: {benign_count}")
    print(f"History saved to: {HISTORY_PATH}")

    print("\nLive capture and prediction completed.")


if __name__ == "__main__":
    main()
