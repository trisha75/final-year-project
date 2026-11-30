import subprocess


def deliver_output(text: str, speak: bool = True) -> None:
    """Display output text and speak non-blockingly via macOS `say`."""
    if not text:
        return
    print(f"[SignISL-X]: {text}")
    if speak:
        try:
            subprocess.Popen(["say", text])
        except FileNotFoundError:
            pass
