import subprocess
import sys

def main():
    print("🚀 Uruchamianie Systemu Analizy Wideo (Single-Process Mode)")
    print("-" * 50)

    print("[1/1] Odpalanie interfejsu (Streamlit)...")
    frontend_process = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "frontend/app.py", "--server.address=localhost", "--logger.level=error"],
        stdout=sys.stdout,
        stderr=sys.stderr
    )

    print("-" * 50)
    print("✅ System działa! Wejdź na: http://localhost:8501")
    print("Wciśnij CTRL+C, aby wyłączyć serwery.")

    try:
        frontend_process.wait()
    except KeyboardInterrupt:
        print("\n🛑 Zamykanie systemu...")
        frontend_process.terminate()
        try:
            frontend_process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            frontend_process.kill()
        print("Zakończono.")

if __name__ == "__main__":
    main()