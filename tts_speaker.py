import platform
import shutil
import subprocess


def speak_text(text: str, voice: str = "Samantha", rate: int = 185, blocking: bool = True) -> bool:
    """
    Speaks `text` aloud using macOS `say` when available.
    Returns True if speech command ran cleanly, False otherwise.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return False

    if platform.system() == "Darwin" and shutil.which("say"):
        cmd = ["say", "-v", voice, "-r", str(rate), cleaned]
        try:
            if blocking:
                subprocess.run(cmd, check=True)
            else:
                subprocess.Popen(cmd)
            return True
        except subprocess.SubprocessError:
            return False

    return False


if __name__ == "__main__":
    sample = "Hello! Sign I S L X voice output is ready."
    print("Speaking:", sample)
    ok = speak_text(sample)
    print("Success :", ok)
