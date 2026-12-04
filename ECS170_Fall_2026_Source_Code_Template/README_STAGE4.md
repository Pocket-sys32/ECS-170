# Stage 4 setup and running the models

For Stage 4, we used the movie reviews for positive and negative classification and the joke dataset for text generation. The code is included in the repo, but the datasets and GloVe file need to be downloaded separately from the files provided for the project.

## Setting up Python

These commands are for Windows PowerShell. Use Python 3.12 and a new environment for Stage 4. If `py -3.12` is not available, install Python 3.12 from [python.org](https://www.python.org/downloads/windows/) first.

From the folder containing the `ECS-170` repo:

```powershell
cd .\ECS-170
Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
py -3.12 -m venv .venv-stage4
& .\.venv-stage4\Scripts\Activate.ps1
cd .\ECS170_Fall_2026_Source_Code_Template
python -m pip install --upgrade pip
```

If the repo is already open, start from `ECS-170` and skip the first `cd` command. Run the rest of the commands below from `ECS170_Fall_2026_Source_Code_Template`, where the `local_code`, `script`, and `data` folders belong.

If PowerShell blocks activation, use `..\.venv-stage4\Scripts\python.exe` in place of `python` after entering the project folder. Activation is only a convenience; the interpreter can be run directly.

For an NVIDIA GPU such as the RTX 3070, install the CUDA build first:

```powershell
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-stage4.txt
```

For CPU training, use:

```powershell
python -m pip install -r requirements-stage4.txt
```

The CUDA option also needs a compatible NVIDIA driver. The [PyTorch installation page](https://pytorch.org/get-started/locally/) has the available installation options. The models use CUDA automatically when PyTorch can access it. CPU training works too, but takes longer.

Check which Python and PyTorch are being used:

```powershell
python -c "import sys, torch; print(sys.executable); print(torch.__version__); print(torch.__file__); print('CUDA available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Use the packages installed in this environment. The setup command clears `PYTHONPATH` for this terminal because an older value pointing to another PyTorch folder can override the installed version.

## Where the data goes

Download and extract the [Stage 4 dataset provided for the project](https://drive.google.com/file/d/1yNr8deq1JO-HNhlAa1yV4Zycjqmr1Hfz/view?usp=sharing) and the [50-dimensional GloVe vectors](https://drive.google.com/file/d/1L9bkfMIyXG3xio2rQaothTU1XwGUcnY4/view?usp=sharing). The scripts currently expect this layout inside the project folder:

```text
data/
  stage_4_data/
    stage_4_data/
      text_classification/
        train/
          neg/    12500 review .txt files
          pos/    12500 review .txt files
        test/
          neg/    12500 review .txt files
          pos/    12500 review .txt files
    text_generation/
      data
    wiki_giga_2024_50_MFT20_vectors_seed_123_alpha_0.75_eta_0.075_combined.txt
```

The repeated `stage_4_data` folder is intentional here because that is the path used by the classification scripts. The generation script uses `text_generation` directly under the outer `stage_4_data` folder. If extraction puts the joke file in the inner folder, copy it into the outer location shown above.

The generation file is named `data` with no extension. It is a CSV with `ID` and `Joke` columns. The GloVe file must contain a word followed by 50 vector values per entry. The three classification scripts set `method_obj.glove_path` to the long filename shown above; if the supplied 50d file has a different name, update that path in `script_rnn.py`, `script_lstm.py`, and `script_gru.py`.

Check the review counts before training:

```powershell
foreach ($split in 'train', 'test') {
    foreach ($sentiment in 'neg', 'pos') {
        $folder = "data/stage_4_data/stage_4_data/text_classification/$split/$sentiment"
        $count = @(Get-ChildItem $folder -File -Filter '*.txt').Count
        Write-Output "$split/$sentiment : $count"
    }
}
```

Each folder should show 12500. The full review dataset has 25000 training reviews and 25000 test reviews. For generation, the loader produces 1460 training jokes, 162 validation jokes, and 4423 vocabulary entries with seed 42.

## Running classification

Run one model at a time:

```powershell
python -u -m script.stage_4_script.script_rnn
python -u -m script.stage_4_script.script_lstm
python -u -m script.stage_4_script.script_gru
```

Each command trains for five epochs, prints the training loss and validation results, then evaluates on all 25000 test reviews. Training uses 22500 reviews, with 2500 held out for validation.

The RNN uses 400 tokens per review, three bidirectional layers, and mean/max pooling. The default LSTM uses 300 tokens, one bidirectional layer, and mean pooling. The GRU uses 300 tokens, one unidirectional layer, and mean pooling. All three start with 50-dimensional GloVe vectors and update the embeddings during training.

Predictions and learning curves are saved under `result/stage_4_result`. The default classification commands replace their existing prediction and curve files, so keep a separate copy of any results you want to preserve before rerunning them. The basic scripts save predictions, not trained-model checkpoints.

## Running generation

For the 25-epoch generation comparison, run:

```powershell
python -u -m script.stage_4_script.script_generate --model rnn --epochs 25
python -u -m script.stage_4_script.script_generate --model lstm --epochs 25
python -u -m script.stage_4_script.script_generate --model gru --epochs 25
```

The script prints validation next-token accuracy after each epoch and generates continuations from three-word prompts. It also prints an original training joke next to a generated continuation. Generation learns its own 50-dimensional embeddings; it does not load GloVe.

The generation command defaults to RNN and 20 epochs if the options are left out, so include both options for the runs above. It restores the epoch with the lowest validation loss before generating text. This means the accuracy printed for the last epoch may differ from the accuracy of the restored model.

Generation output is printed in the terminal. To keep it, save a log, for example:

```powershell
New-Item -ItemType Directory -Force result/stage_4_result | Out-Null
python -u -m script.stage_4_script.script_generate --model gru --epochs 25 2>&1 | Tee-Object -FilePath result/stage_4_result/gru_generation.log
```

The generation script itself does not save a checkpoint or a learning-curve image.

To make the generation learning curves from the saved log:

```powershell
python -m script.stage_4_script.plot_generation_log result/stage_4_result/gru_generation.log
python -m unittest script.stage_4_script.test_generation_log -v
```

This saves a plot next to the log. It shows training/validation loss, validation next-token accuracy, and the restored epoch. Use the same steps for the RNN and LSTM logs.

## Comparing the results

The saved classification predictions in the repo reproduce the report's rounded test accuracies: RNN 88.78%, LSTM 87.22%, and GRU 85.78%. Training again can give different scores because the original classification runs did not record fixed training seeds. Generated text can also vary with the sampling seed and runtime.

The committed LSTM currently uses AdamW with zero weight decay, while the report describes Adam. The RNN, GRU, and generation models use Adam. This is a difference between the report and current code, so the instructions here describe the code as it runs.

## Verified commands and grading evidence

All six training entrypoints above were run from an isolated copy of the committed source with the supplied local datasets. The three classifiers completed five epochs, and the RNN, LSTM, and GRU generators each completed 25 epochs. All six exited with code 0 in Python 3.12.14 with PyTorch 2.11.0+cu128 on an RTX 3070. The dependency installation in this environment also passed `python -m pip check`.

The logs and a command summary are included in [result/stage_4_result/verification_20261203](result/stage_4_result/verification_20261203). The generation learning curves in that folder were made from those logs. These are fresh verification runs, separate from the original report's saved classification predictions.

The verification classification accuracies were RNN 88.78%, LSTM 87.48%, and GRU 86.27%. The original saved predictions still give RNN 88.78%, LSTM 87.22%, and GRU 85.78%. Do not replace one set of numbers with the other without identifying which run is being reported.

For the verified GRU generation run, epoch 25 printed 27.17% next-token accuracy; the lower-loss checkpoint restored from epoch 24 had 26.83%. The exact generated sentences did not match every quotation in the submitted report. The logs show the actual continuations for the tested prompts and sampling seeds.

The code, setup instructions, and observed results can be checked with these files. Full credit is still determined by the instructor, including the report's accuracy, experiment coverage, and submission policy. The optimizer description and generation-result differences above should be explained when requesting a regrade.

## If something fails to start

If Python cannot find `local_code`, run the commands from `ECS170_Fall_2026_Source_Code_Template` and use `python -m` as shown above. If the loader reports no reviews, check the nested folder path and all four review counts. If it cannot find GloVe or the joke file, check the exact file locations above.

The first training update appears after a full epoch, so there can be a wait after the dataset and GloVe messages. If the GPU is not available, check that the NVIDIA driver and CUDA-enabled PyTorch are installed in the active environment. A crash after the final output is still an error; check the exit code with `$LASTEXITCODE` rather than assuming that printed results mean the process exited successfully.
