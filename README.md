# Whisperx-App
Manage whisperx model locally with ease.


## Quick start
For a complete installation guide, look into the next section.  
Once the environment has been correctly setup, open a terminal from the repository root directory and run:
```
python ./main.py --file ./test_data/audio1.wav
#output in ./test_data/audio1.txt
```

Process all the audio files inside a folder:
```
python ./main.py --dir ./test_data
#output in ./test_data/output
```




## Installation
### Prerequisites: 
**Windows**
- Python 3.10 from python.org (check "Add Python to PATH" during install)
- ffmpeg: `winget install ffmpeg`
- Microsoft C++ Build Tools: download from https://visualstudio.microsoft.com/visual-cpp-build-tools/, select "Desktop development with C++" during install

**macOS**
- Python 3.10 from python.org
- Homebrew: https://brew.sh
- ffmpeg: `brew install ffmpeg`
- Xcode Command Line Tools: `xcode-select --install`

### Steps:  
- Open a terminal in the current folder, create venv with python 3.10, then activate:
```
py -3.10 -m venv venv #macos: python3.10 -m venv venv
./venv/Scripts/activate #macos: source venv/bin/activate
python --version #should return 3.10.xx
```
- Optionally, select venv as python interpreter on vs code with ctrl+shift+p
- Install requirements
```
pip install -r requirements.txt
```
- Now create a free account on huggingface.co
- Go to `Settings → Access Tokens → New token` to create a token, read permission is enough, then copy the token.
- Create a .env file in the root directory using the template and copy the token inside it. Leave the other parameters unchanged for now
- Then accept repository terms on https://huggingface.co/pyannote/speaker-diarization-3.1, https://huggingface.co/pyannote/segmentation-3.0, https://huggingface.co/pyannote/speaker-diarization-community-1 by clicking "Agree and access repository"


# Notes
To convert mp4 to wav with ffmpeg:
```
ffmpeg -i audio1.mp4 -ar 16000 -ac 1 audio1.wav
```