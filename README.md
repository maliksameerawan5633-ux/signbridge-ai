# signbridge-ai
An AI-powered multilingual sign language translator built for universal accessibility. Recognizes diverse regional sign languages worldwide—including ASL, BSL, and PSL—and translates them into real-time text and speech across multiple spoken languages, empowering seamless global communication for the deaf community.

> **Status: early development.** Only live hand detection (Milestones 1-2) is implemented.
> Sign recognition, translation, and speech are **not implemented yet**; no sign language is supported so far.

## Setup (Windows, Python 3.11)
```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run the webcam hand detector
```powershell
python main.py
```
Press `q` or `Esc` to quit. Use `python main.py --camera 1` to try another camera.

## Run tests
```powershell
python -m pytest tests -v
```
