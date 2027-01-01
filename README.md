![](images/BriteKit-Logo-Tagline-Colour.png)

## Getting Started

- [Introduction](#introduction)
- [License](#license)
- [Installation](#installation)
- [Configuration](#configuration)
- [Core ML on Apple Silicon](#core-ml-on-apple-silicon)
- [Downloading Recordings](#downloading-recordings)
- [Managing Training Data](#managing-training-data)
- [Training](#training)
- [Testing](#testing)
- [Tuning](#tuning)
- [Ensembling](#ensembling)
- [Calibrating](#calibrating)

## More Information

- [Spectrograms](#spectrograms)
- [Backbones and Classifier Heads](#backbones-and-classifier-heads)
- [Metrics](#metrics)
- [Data Augmentation](#data-augmentation)
- [Development Environment](#development-environment)

## Reference Guides

- [Command Reference](https://github.com/jhuus/BriteKit/blob/master/command-reference.md)
- [Command API Reference](https://github.com/jhuus/BriteKit/blob/master/command-api-reference.md)
- [General API Reference](https://github.com/jhuus/BriteKit/blob/master/api-reference.md)
- [Configuration Reference](https://github.com/jhuus/BriteKit/blob/master/config-reference.md)

# Getting Started

-----

## Introduction
BriteKit (Bioacoustic Recognizer Toolkit) is a Python package that facilitates the development of bioacoustic recognizers using deep learning.
It provides a command-line interface (CLI) as well as a Python API, to support functions such as:
- downloading recordings from Xeno-Canto, iNaturalist, and YouTube (optionally using Google Audioset metadata)
- managing training data in a SQLite database
- training models
- testing, tuning and calibrating models
- reporting
- deployment and inference

To view a list of BriteKit commands, type `britekit --help`. You can also get help for individual commands, e.g. `britekit train --help` describes the `train` command.
When accessing BriteKit from Python, the `britekit.commands` namespace contains a function for each command, as documented [here](command-api-reference.md).
The classes used by the commands can also be accessed, and are documented [here](api-reference.md).
## License
BriteKit is distributed under the terms of the [MIT](https://spdx.org/licenses/MIT.html) license.
## Installation
Install BriteKit in a [virtual environment](https://docs.python.org/3/library/venv.html).

```console
pip install britekit
```

The standard installation includes TorchCodec on Linux, Windows and Apple silicon Macs
running macOS 14 or newer with native arm64 Python. On those Macs, pip also installs
`coremltools` for [Core ML scoring](#core-ml-on-apple-silicon) with Python 3.11–3.13.
With Python 3.14, the standard installation uses PyTorch on MPS.

The `Audio` recording loader tries TorchCodec first. TorchCodec 0.17 requires PyTorch 2.11
or later and shared FFmpeg libraries. If TorchCodec is unavailable or cannot decode a
recording, BriteKit automatically falls back to PyAV. For damaged recordings, PyAV keeps
only the audio before the first damaged packet to preserve timestamps.

For NVIDIA CUDA 12.6 on Windows with Python 3.11–3.13, install the matching PyTorch builds:
```
pip uninstall -y torch torchvision torchaudio
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu126
```
Note that cu126 refers to CUDA 12.6.\
Once BriteKit is installed, initialize a working environment using the `init` command:
```console
britekit init --dest=<directory path>
```
This creates the directories needed and installs sample files. If you omit `--dest`, it will create
directories under the current working directory, which is the most common use case.
## Configuration
Configuration parameters are documented [here](config-reference.md). After running `britekit init`, the file `yaml/base_config.yaml` contains all parameters in YAML format.
Most CLI commands have a `--config` argument that allows you to specify the path to a YAML file that overrides selected parameters. For example, when running the [train](https://github.com/jhuus/BriteKit/blob/master/command-reference.md#britekit-train) command,
you could provide a YAML file containing the following:
```
train:
  model_type: "effnet.4"
  learning_rate: .002
  drop_rate: 0.1
  num_epochs: 20
```
This overrides the default values for `model_type`, `learning_rate`, `drop_rate` and `num_epochs`. When using the API, you can update configuration parameters like this:
```
import britekit as bk
cfg = bk.get_config()
cfg.train.model_type = "effnet.4"
```
## Core ML on Apple Silicon

BriteKit uses Core ML by default on Apple silicon when the device is `mps` and every
selected checkpoint has a matching Core ML package. Use macOS 14 or newer and native
arm64 Python 3.11–3.13. No YAML override is needed.

If your models already include `.mlpackage` directories, you can run `britekit analyze`
directly. Otherwise, export your checkpoints once, then analyze a recording.

```sh
britekit ckpt-coreml -i data/ckpt
britekit analyze -i recording.wav
```

Keep each `.mlpackage` beside its matching `.ckpt`. If you use a different model directory,
pass it to `ckpt-coreml -i` and `analyze --ckpt`. For HawkEars low-band checkpoints,
use `britekit ckpt-coreml -i data/ckpt-low-band`. Re-export after replacing checkpoints.
This overwrites packages of the same name.

Look for `Using Core ML` in the log. If BriteKit cannot load Core ML Tools or a matching
package for every selected checkpoint, it uses PyTorch on MPS for the whole ensemble.
You can still score new checkpoints before exporting them. CPU and CUDA inference
are unchanged.

To use PyTorch on MPS, save the following as `pytorch.yaml` and run
`britekit analyze -c pytorch.yaml -i recording.wav`.

```yaml
infer:
  coreml: false
```

Set `infer.coreml` to `true` to require Core ML and report an error if it cannot load.
Omit the setting or use `null` to restore automatic selection.

Core ML runs the model forward pass. BriteKit prepares audio, applies calibration
and combines scores. Embeddings use PyTorch.

- The default export accepts 1–16 clips. Set `infer.coreml_block_size` (default 16)
  no higher than the export limit set by `--batch-size`.
- The inference window must match the export. The exporter uses the checkpoint's
  duration unless you supply `audio.spec_duration` in YAML or pass `--duration`.
- `infer.coreml_compute_units` defaults to `all`. Use `cpu_and_gpu` to exclude the
  Neural Engine. CPU-only Core ML is unsupported.
- Exports use FP16 by default. Use `--precision fp32` for precision comparisons.
- To export on another platform that supports Core ML Tools, install the extra with
  `python -m pip install 'britekit[coreml]'`.

## Downloading Recordings
The [inat](https://github.com/jhuus/BriteKit/blob/master/command-reference.md#britekit-inat), [xeno](https://github.com/jhuus/BriteKit/blob/master/command-reference.md#britekit-xeno) and [youtube](https://github.com/jhuus/BriteKit/blob/master/command-reference.md#britekit-youtube) commands make it easy to download recordings from Xeno-Canto, iNaturalist and YouTube. For iNaturalist it is important to provide the scientific name. For example, to download recordings of the American Green Frog (lithobates clamitans), type:
```
britekit inat --name "lithobates clamitans" --output <output-path>
```
For Xeno-Canto, use `--name` for the common name or `--sci` for the scientific name. For YouTube, specify the ID of the corresponding video. For example, specify `--id K_EsxukdNXM` to download the audio from https://www.youtube.com/watch?v=K_EsxukdNXM.

The [audioset](https://github.com/jhuus/BriteKit/blob/master/command-reference.md#britekit-audioset) command lets you download using [Google Audioset](https://research.google.com/audioset/), which is metadata that classifies sounds in YouTube videos. Audioset was released in March 2017, so any videos uploaded later than that are not included. Also, some videos that are tagged in Audioset are no longer available. Type `britekit audioset --help` for more information.
## Managing Training Data
Once you have a collection of recordings, the steps to prepare it for training are:
1. Extract spectrograms from recordings and insert them into the training database.
2. Curate the training spectrograms.
3. Create a pickle file from the training data.
4. Provide the path to the pickle file when running training.

Suppose we have a folder called `recordings/cow`. To generate spectrograms and insert them into the training database, we could type `britekit extract-all --name Cow --dir recordings/cow`. This will create a SQLite database in `data/training.db` and populate it with spectrograms using the default configuration, assigning the class name "Cow".
To browse the database, you can use [DB Browser for SQLite](https://sqlitebrowser.org/), or a similar application.
That will reveal the following tables:
- Class: classes that the recognizer will be trained to identify, e.g. species of bird, mammal or amphibian
- Category: categories such as Bird, Mammal or Amphibian
- Source: sources of recordings, e.g. Xeno-Canto or iNaturalist.
- Recording: individual recordings
- Segment: fixed-length sections of recordings
- SpecGroup: groups of spectrograms that share spectrogram parameters
- SpecValue: spectrograms, each referencing a Segment and SpecGroup
- SegmentClass: associations between Segment and Class, to identify the classes that occur in a segment

There are commands to add or delete database records, e.g. [add-cat](https://github.com/jhuus/BriteKit/blob/master/command-reference.md#britekit-add-cat) and [del-cat](https://github.com/jhuus/BriteKit/blob/master/command-reference.md#britekit-del-cat) to add or delete a category record. In addition, specifying the `--cat` argument with the [extract-all](https://github.com/jhuus/BriteKit/blob/master/command-reference.md#britekit-extract-all) or [extract-by-image](https://github.com/jhuus/BriteKit/blob/master/command-reference.md#britekit-extract-by-image) commands will add the required category record if it does not exist. You can plot database spectrograms using [plot-db](https://github.com/jhuus/BriteKit/blob/master/command-reference.md#britekit-plot-db), or plot spectrograms for recordings using [plot-rec](https://github.com/jhuus/BriteKit/blob/master/command-reference.md#britekit-plot-rec) or [plot-dir](https://github.com/jhuus/BriteKit/blob/master/command-reference.md#britekit-plot-dir). Once you have a folder of spectrogram images, you can manually delete or copy some of them. The [extract-by-image](https://github.com/jhuus/BriteKit/blob/master/command-reference.md#britekit-extract-by-image) command will then extract only the spectrograms corresponding to the given images. Similarly, the [del-seg](https://github.com/jhuus/BriteKit/blob/master/command-reference.md#britekit-del-seg) command will delete segments, and their spectrograms, corresponding to the images in a directory.

It is important to tune spectrogram parameters such as height, width, maximum/minimum frequency and window length for your specific application. This is discussed more in the [tuning](#tuning) section below, but for now be aware that you can set specific parameters in a YAML file to pass to an extract or plot command. For example:
```
audio:
  min_freq: 350
  max_freq: 4000
  win_length: .08
  spec_height: 192
  spec_width: 256
```
The FFT window length is specified as a fraction of a second: .08 seconds in this example. That way the real window length does not vary if you change the sampling rate. As a rule of thumb, the sampling rate should be about 2.1 times the maximum frequency. Using the theoretically correct value of 2.0 can sometimes lead to implementation artifacts in the highest frequencies. Before training your first model, it is advisable to examine some spectrogram images and choose settings that seem reasonable as a starting point. For example, the frequency range needed for your application may be greater or less than the defaults.

The SpecGroup table allows you to easily experiment with different spectrogram settings. Running [extract-all](https://github.com/jhuus/BriteKit/blob/master/command-reference.md#britekit-extract-all) or [extract-by-image](https://github.com/jhuus/BriteKit/blob/master/command-reference.md#britekit-extract-by-image) creates spectrograms assigned to the default SpecGroup, if none is specified. Once you have curated some training data, use the [reextract](https://github.com/jhuus/BriteKit/blob/master/command-reference.md#britekit-reextract) command to create another set of spectrograms, assigned to a different SpecGroup. That way you can keep spectrograms with different settings for easy experimentation.
## Training
The [pickle-train](https://github.com/jhuus/BriteKit/blob/master/command-reference.md#britekit-pickle-train) command creates a binary pickle file (`data/training.pkl` by default), which is the source of training data for the [train](https://github.com/jhuus/BriteKit/blob/master/command-reference.md#britekit-train) command. Reading a binary file is much faster than querying the database, so this speeds up the training process. Also, this provides a simple way to select a SpecGroup, and/or a subset of classes for training. For training, you should always provide a config file to override some defaults. Here is an expanded version of the earlier example:
```
train:
  training_data: "data/low_freq.pkl"
  model_type: "effnet.4"
  head_type: "basic_sed"
  learning_rate: .002
  drop_rate: 0.1
  drop_path_rate: 0.1
  val_portion: 0.1
  num_epochs: 20
```
The `training_data` and optional `test_data` settings accept legacy pickle files
or indexed store directories. Existing YAML files can still use `train_pickle`
and `test_pickle`.

The `model_type` parameter can be "timm.x" for any model x supported by [timm](https://github.com/huggingface/pytorch-image-models). However, many bioacoustic recognizers benefit from a smaller model than typical timm models. Therefore BriteKit provides a set of scalable models, such as "effnet.3" and "effnet.4", where larger numbers indicate larger models. The scalable models are:
| Model | Original Name | Comments | Original Paper |
|---|---|---|---|
| bknet | GENet | A custom implementation of the timm gernet, which is an implementation of GENet. Fast, useful for all but the smallest models. | [here](https://arxiv.org/abs/2006.14090) |
| dla | DLA | Slow and not good for large models, but works well for some very small models. | [here](https://arxiv.org/abs/1707.06484) |
| effnet | EfficientNetV2 | Medium speed, widely used, useful for all sizes. | [here](https://arxiv.org/abs/2104.00298) |
| gernet | GENet | Scalable configurations of the timm gernet model. Fast, useful for all but the smallest models. | [here](https://arxiv.org/abs/2006.14090) |
| hgnet |  HgNetV2| Medium-fast, useful for all but the smallest models. | not published |
| iformer | iFormer | Medium speed, and excellent accuracy for medium to large models. Not tested yet for very small models. | [here](https://arxiv.org/abs/2501.15369) |
| vovnet | VovNet  | Medium-fast, useful for all sizes. | [here](https://arxiv.org/abs/1904.09730) |

For very small models, say with less than 10 classes and just a few thousand training spectrograms, DLA and VovNet are good candidates. As model size increases, DLA becomes slower and less appropriate. Of course, it is best to try different models and model sizes to see which works best for your application.

If `head_type` is not specified, BriteKit uses the default classifier head defined by the model. However, you can also specify any of the following head types:
| Head Type | Description |
|---|---|
| basic | A basic MLP classifier head. |
| effnet | The MLP classifier head used in EfficientNetV2. |
| hgnet | The MLP classifier head used in HgNetV2. |
| temporal_sed | A SED (sound event detection) head, which outputs more granular scores than MLP heads (per-frame instead of per-segment).  |

Previous BriteKit versions included other SED head types, which have been superseded by temporal_sed. The `hidden_channels` parameter controls the size of the temporal_sed head. It is also affected by the `lse_temp` and `two_way` parameters. See the discussion of [Backbones and Classifier Heads](#backbones-and-classifier-heads) below for more information on classifier heads.

You can specify `val_portion` > 0 to run validation on a portion of the training data, or `num_folds` > 1 to run k-fold cross-validation. In the latter case, training output will be in logs/fold-0/version_x etc. Otherwise it is under logs/version_x. Output from the first training run is saved in version_0, and the version number is incremented in subsequent runs. To view graphs of the loss and learning rate, type `tensorboard --logdir <log directory>`. This will launch an embedded web server and display a URL that you can use to view graphs such as the learning rate in a web browser.

## Testing
To run a test, you need to annotate a set of test recordings, analyze them with your model or ensemble, and then run the [rpt-test](https://github.com/jhuus/BriteKit/blob/master/command-reference.md#britekit-rpt-test) command (although test annotations are also used by the [calibrate](https://github.com/jhuus/BriteKit/blob/master/command-reference.md#britekit-calibrate), [ensemble](https://github.com/jhuus/BriteKit/blob/master/command-reference.md#britekit-ensemble), [plot-test](https://github.com/jhuus/BriteKit/blob/master/command-reference.md#britekit-plot-test), [rpt-ann](https://github.com/jhuus/BriteKit/blob/master/command-reference.md#britekit-rpt-ann), [rpt-epochs](https://github.com/jhuus/BriteKit/blob/master/command-reference.md#britekit-rpt-epochs), [rpt-iou](https://github.com/jhuus/BriteKit/blob/master/command-reference.md#britekit-rpt-iou) and [tune](https://github.com/jhuus/BriteKit/blob/master/command-reference.md#britekit-tune) commands). Annotations must be saved in a CSV file with a defined format. For initial testing and tuning it is best to annotate each relevant sound (per-segment), but for later usage you may wish to use per-block (e.g. minute) or per-recording annotations. Per-recording annotations are defined in a CSV file with these columns:
| Column | Description |
|---|---|
| recording | Just the stem of the recording name, e.g. XC12345, not XC12345.mp3. |
| classes | Defined classes found in the recording, separated by commas. For example: AMCR,BCCH,COYE.

Per-block annotations are defined in a CSV file with these columns:
| Column | Description |
|---|---|
| recording | Just the stem of the recording name, as above. |
| block | 1 for the first block (e.g. minute), 2 for the second, etc. |
| classes | Defined classes found in that block, if any, separated by commas.

Per-segment annotations are recommended, and are defined in a CSV file with these columns:
| Column | Description |
|---|---|
| recording | Just the stem of the recording name, as above. |
| class | Identified class.
| start_time | Where the sound starts, in seconds from the start of the recording.
| end_time | Where the sound ends, in seconds from the start of the recording.

Run [analyze](https://github.com/jhuus/BriteKit/blob/master/command-reference.md#britekit-analyze) with `--min_score 0` to save the full range of scores needed to calculate the [metrics](#metrics). For segment tests, use the same [evaluation segment length](#evaluation-segment-length) for all recognizers.

It's usually best for a test to consist of a single directory of recordings, containing a file called annotations.csv. If that directory is called recordings and you run analyze specifying `--output recordings/labels`, you could generate test reports as follows:
```
britekit rpt-test -a recordings/annotations.csv -l labels -o <output-dir>
```
If your annotations were per-block or per-recording, you would specify the `--granularity block` or `--granularity recording` argument (`--granularity segment` is the default).

For segment tests, add `--min-segments 5` to include only classes with at least five positive segments in macro PR-AUC. Multiple calls of a species in the same segment count once. The same filter applies to the macro component of combined PR-AUC and PW-AUC. The summary lists excluded classes. Micro scores, per-class reports, ROC-AUC and threshold curves still use their usual class sets. Omit the option to include all annotated classes.

### Choosing a confidence threshold

For segment, block and recording tests, `rpt-test` writes `pr_per_threshold_combined.csv` and `pr_per_threshold_combined.png`. Each row evaluates one distinct score from the trained prediction matrix. Scores equal to the threshold count as predictions. The plot shows combined precision and recall against that same threshold.

- **Macro precision** averages precision across annotated classes with at least one prediction. A class with only false positives contributes zero. If no annotated class has a prediction, macro and combined precision are undefined and their CSV cells are blank.
- **Macro recall** averages recall across all annotated classes. A missed class contributes zero.
- **Micro precision and recall** pool detections across all trained classes, including false positives for classes absent from the annotations.
- **Combined precision and recall** each average the corresponding macro and micro values with equal weight. The CSV includes both components and the number of annotated classes with predictions. Check this count because precision can rise when a difficult class stops receiving predictions.

For precision targets of 0.80, 0.85, 0.90 and 0.95, `summary_report.txt` gives the lowest observed threshold meeting the target, combined precision and recall at that threshold, and annotated class coverage. It compares unrounded values and reports `not reached` when no score qualifies. Precision can decrease at higher thresholds, so check the CSV for the specific threshold you plan to use.

For a target that applies to all detections pooled together, use `precision_micro_trained` in the CSV.

## Tuning
Before tuning your model, you need to create a good test, as described in the previous section. Then you can use the [tune](https://github.com/jhuus/BriteKit/blob/master/command-reference.md#britekit-tune) command to find optimal settings for a given test. If you are only tuning inference parameters, you can run many iterations very quickly, since no training is needed. To tune training hyperparameters, many training runs are needed, which takes longer. You can also use the [tune](https://github.com/jhuus/BriteKit/blob/master/command-reference.md#britekit-tune) command to tune audio and spectrogram settings. In that case, every iteration extracts a new set of spectrograms, which takes even longer.

Here is a practical approach:
1. Review spectrogram plots with different settings, especially `spec_duration`, `spec_width`, `spec_height`, `min_frequency`, `max_frequency` and `win_length`. Then choose reasonable-looking initial settings. For example, if all the relevant sounds fall between 1000 and 5000 Hz, set min and max frequency accordingly.
2. Tune the main training hyperparameters, especially `model_type`, `head_type` and `num_epochs`.
3. Tune the audio/spectrogram hyperparameters.
4. Tune data augmentation hyperparameters, which are described in the [Data Augmentation](#data-augmentation) section below.
5. Tune the inference `audio_power` hyperparameter.
6. Perform a second tuning pass, starting at step 2 above.

See [Metrics](#metrics) for guidance on comparing runs. If you are using a SED classifier head, it is also worth tuning `segment_len` and `overlap`.

To run the [tune](https://github.com/jhuus/BriteKit/blob/master/command-reference.md#britekit-tune) command, you would typically use a config YAML file as described earlier, plus a special tuning YAML file, as in this example:
```
- name: spec_width
  type: int
  bounds:
  - 256
  - 512
  step: 64
```
This gives the name of the parameter to tune, its data type, and the bounds and step sizes to try. In this case, we want to try `spec_width` values of 256, 320, 384, 448 and 512. You can also tune multiple parameters at the same time, by simply appending more definitions similar to this one. Parameters that have a choice of defined values rather than a range are specified like this:
```
- name: head_type
  type: categorical
  choices:
  - "effnet"
  - "hgnet"
  - "basic_sed"
```
When running the [tune](https://github.com/jhuus/BriteKit/blob/master/command-reference.md#britekit-tune) command, you can ask it to test all defined combinations based on the input, or to test a random sample. To try 100 random combinations, add the argument `--tries 100`. To tune audio/spectrogram parameters, add the `--extract` argument. To tune inference only, add the `--notrain` argument.

Training is non-deterministic, and results for a given group of settings can vary substantially across multiple training runs. Therefore it is important to specify the `--runs` argument, indicating how often training should be run for a given set of values.

As an example, to find the best `spec_width` value, we could type a command like this:
```
britekit tune -c yaml/my_train.yml -p yaml/my_tune.yml -a my_test/annotations.csv -o output/tune-spec-width --runs 5 --extract
```
This will perform an extract before each trial, and use the average score from 5 training runs in each case. By default, `tune` uses micro-averaged ROC-AUC. To optimize combined PR-AUC, add `--metric combo_pr`.

## Ensembling
Combining multiple checkpoints in an ensemble is a quick and easy way to improve classifier results. This can be especially powerful when different model architectures are used, but even with the same model type and training protocol, ensembling almost always improves results.

Using an ensemble is very easy - just copy all the ensemble checkpoint files to the data/ckpt directory (or whichever directory is specified by the `ckpt_folder` configuration parameter). With too many models in an ensemble, inference will become very slow, and at some point there is no benefit to adding more checkpoints anyway. In most cases an ensemble of 3-6 checkpoints is best.

Given a per-segment test and a directory containing checkpoints, use the [ensemble](https://github.com/jhuus/BriteKit/blob/master/command-reference.md#britekit-ensemble) command to find the highest-scoring ensemble of a given size.

## Calibrating
By default, the scores or predictions generated by your models may not align well with probabilities. Ideally, a score of .8 should be correct about 80% of the time, but for a given ensemble it might actually be correct 70% or 90% of the time. Aligning output predictions with probabilities is called calibration.

Use the [calibrate](https://github.com/jhuus/BriteKit/blob/master/command-reference.md#britekit-calibrate) command to calibrate your model or ensemble. Given a per-segment test and inference output it will generate a graph showing the uncalibrated and calibrated scores. Calibrated scores are based on a corresponding scaling coefficient and intercept. To use these values, set the `scaling_coefficient` and `scaling_intercept` parameters in your inference configuration.

# More Information

-----

## Spectrograms
### Height and Width
When choosing spectrogram height and width, keep the following considerations in mind:
1. Some models requires image height and width to be multiples of 32.
2. If the width is not divisible by the duration in seconds, temporal alignment issues may arise.
3. If the sampling rate is not divisible by the width-per-second, temporal alignment issues may arise.

Temporal alignment is usually only a problem when issues 2 and 3 are very pronounced. Small deviations are usually not a problem.
### Window Length
As described earlier, BriteKit differs from most packages in specifying FFT window length in fractional seconds. For example, a window length of 2048 with a sampling rate of 32000 would be specified as .064 (2048/32000). If it was specified as 2048 and you later changed the sampling rate, the effective window length would also change, which might not be what you intended.

Shorter window lengths give better temporal resolution and longer ones give better frequency resolution. This is easy to see by plotting a few examples. Window length is therefore an important tuning parameter, and the optimal value depends on the application.
### Frequency Scales
BriteKit supports three frequency scales: mel, linear and log, with mel as the default. The mel scale is very close to linear up to 1 KHz and very close to log above that. Implementations differ from theory, so it is always best to look at a few samples before choosing a scale. For example, mel scale with a frequency range of 0-200 Hz should be linear in theory, but is not useful due to implementation issues.
### Amplitude Scales
By default, spectrograms use a magnitude scale. Squaring the magnitudes gives a power scale, and taking 10*log10(power) gives a decibel scale. BriteKit normalizes all spectrogram values to the range [0, 1], since neural networks work best with values in a narrow range. This plot shows the different normalized amplitude scales:

![](images/amplitude_scales.png)

Compared to the magnitude scale, the power scale reduces most values, which makes spectrograms look much fainter. The decibel scale increases most values, so spectrograms look very bright and quiet sounds become visible. Taking the square root of the magnitude gives a result between the magnitude and decibel scales. In BriteKit this can be achieved by tuning the audio_power parameter, where a value of 0.5 will yield a square root as shown above.

For new models, we recommend setting `convert_to_db: true` and leaving `decibels: false` in the `audio` section of your YAML configuration. This makes the decibel scale compatible with BriteKit's [data augmentation](#data-augmentation). During training, BriteKit applies augmentations such as mixing spectrograms and adding noise on the linear magnitude or power scale, then converts the result to decibels and normalizes it. At inference time, BriteKit applies the same conversion using the settings saved in the model checkpoint.

## Backbones and Classifier Heads
Image classifiers are constructed as layers, which are grouped into a "backbone" and a "classifier head". Most of the layers form the backbone, with just the last few forming the classifier head. The backbone converts the input to a simplified representation that can then be classified by the head. Traditionally, image classifier heads used a design called MLP or multi-layer perceptron, named after the [very first neural network](https://bpb-us-e2.wpmucdn.com/websites.umass.edu/dist/a/27637/files/2016/03/rosenblatt-1957.pdf). For spectrogram classification, [SED (sound event detection) heads](https://arxiv.org/abs/1903.00765) have proven to be effective.

The backbone outputs a feature map, which has time in the horizontal dimension and features in the vertical dimension. Compared to the input spectrogram, the time dimension is coarser, and frequencies are replaced with features. Typically a spectrogram has 64 to 128 samples per second, while the backbone output has only 4. MLP heads use matrix multiplication to process the whole feature map at once. SED heads process the input frames as a time series, and output a score for each frame. For example, with 3-second spectrograms and 4 frames per second, an MLP head outputs 1 score and a SED head outputs 12. The BriteKit Predictor class therefore returns two values: a score array and a frame map. The frame map is null when MLP heads are used, and it contains individual frame scores for SED heads.

<a id="metrics-pr-auc-and-roc-auc"></a>

## Metrics

When comparing bird sound recognizers, we recommend **PW-AUC(3)** because it gives more weight to gains in recall at high precision. For a more intuitive summary, report **recall at 85% combined precision**. You can find both in `summary_report.txt` from `britekit rpt-test`.

### Why precision matters for rare species

Suppose only 50 of 10,000 audio segments contain American Crow calls. **Recall** is the fraction of those 50 segments a recognizer finds. Two recognizers each find 40, so both have 80% recall.

| Recognizer | True positives | False positives | Precision | Specificity |
|---|---:|---:|---:|---:|
| A | 40 | 60 | 40.0% | 99.4% |
| B | 40 | 30 | 57.1% | 99.7% |

**Precision** is the fraction of detections that are correct. **Specificity** is the fraction of the 9,950 segments without crow calls that the recognizer correctly rejects. Halving the false positives raises precision by 17.1 percentage points (from 40/100 to 40/70), but specificity rises by just 0.3 percentage points.

### PR-AUC and ROC-AUC

Lowering the confidence threshold can increase both true and false positives. As the threshold drops from 1 to 0, recall usually starts near zero and rises to 100%. Both plots below use recall on the horizontal axis, so the area under each curve (AUC) measures the average value on the vertical axis over the full range of recall.

![Precision plotted against recall](images/PR-AUC.png)

**PR-AUC**, the area under the precision-recall curve, measures average precision across recall values. BriteKit uses [average precision (AP)](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html), which weights precision at each threshold by the gain in recall. Joining the points with straight lines (trapezoidal integration) can give a different result.

![Specificity plotted against recall](images/ROC-AUC.png)

**ROC-AUC** (also called AUROC) measures average specificity over the same range of recall. A conventional receiver operating characteristic (ROC) curve plots recall against the false positive rate (FPR), the fraction of negative segments incorrectly flagged. Plotting specificity (1 − FPR) against recall preserves the area under the curve.

If the improvement in the crow example holds across a range of recall values, PR-AUC can increase substantially while ROC-AUC barely changes. That's why we prefer PR-AUC when most segments are negative for any given species.

### Combining scores across species

**Macro PR-AUC** averages AP across annotated species, giving each species equal weight. This is also called class-wise mean average precision (cmAP). It measures how well the recognizer ranks detections within each species. False positives for species absent from the annotations have no effect. A false detection for one species can also score higher than a correct detection for another without hurting either species' AP.

**Micro PR-AUC** pools scores and annotations before calculating AP. It rewards correct ranking both within and across species, which matters when all species share one confidence threshold. Common species generally have more influence on this score.

**Combined PR-AUC** is the arithmetic mean of macro PR-AUC over annotated species and micro PR-AUC over all species in the prediction files (called *trained classes* in the report). This accounts for false positives for unannotated species while limiting the influence of common species.

### Precision-weighted AUC

A gain in recall may be of little practical use if most of the additional detections are false alarms. To calculate **PW-AUC(γ)**, BriteKit multiplies each gain in recall by precision raised to the power γ. It sums these contributions separately for each species and for the pooled predictions, then averages the macro and micro scores as above.

With γ = 1, the result is combined PR-AUC. BriteKit also reports **PW-AUC(2)** and **PW-AUC(3)**. With γ = 3, the same gain in recall contributes 64 times as much at 80% precision as at 20% precision.

### Recall at a target precision

At each confidence threshold, BriteKit averages macro and micro precision, and separately averages macro and micro recall. In `summary_report.txt`, the entry for `Precision >= 0.85` gives the highest combined recall achievable at or above 85% combined precision. In our tests, this measure tracked PW-AUC closely across different inference settings.

Combined precision of 85% does not necessarily mean that 85% of all detections are correct. **Micro precision** over all trained classes measures that fraction. See [Choosing a confidence threshold](#choosing-a-confidence-threshold) for the report columns and available targets.

### Evaluation segment length

Choose a segment length that reflects how precisely you need to locate sounds in time. Shorter segments make scores more sensitive to timing errors. Longer segments can group several calls of the same species into a single positive example.

For a fair comparison, use the same fixed-length, non-overlapping segments for all recognizers. Scores can depend on how segment boundaries line up with a model's input windows. If you're comparing different window lengths or overlaps, try a second evaluation segment length to see whether the ranking holds.

For models with frame-level scores, use `--seg <seconds>` with `britekit analyze` to set the evaluation segment length and `--min_score 0` to save all scores. `rpt-test` reads the segment length from the prediction files.

## Data Augmentation
Data augmentation reduces overfitting by artificially expanding the training dataset. During training, BriteKit randomly transforms spectrograms, so the model sees different variations of the same training samples across epochs. This helps the model generalize to real-world recordings.

### Augmentation Types
BriteKit supports the following augmentation types:

| Augmentation | Description |
|---|---|
| add_real_noise | Merges a noise spectrogram from the training database with the current spectrogram. Requires a "Noise" class in training data. |
| add_white_noise | Adds random Gaussian noise to the spectrogram. |
| blur | Applies Gaussian blur to soften spectrogram details. |
| flip_horizontal | Flips the spectrogram horizontally (time reversal). |
| freq_mask | Masks random frequency bands with zeros (SpecAugment-style). |
| shift_horizontal | Shifts the spectrogram left or right in time. |
| speckle | Adds multiplicative noise (speckle pattern). |
| time_mask | Masks random time segments with zeros (SpecAugment-style). |

### Configuration
Augmentation is enabled by default. To configure it, create a YAML file like this:

```
train:
  augment: true
  max_augmentations: 1
  prob_simple_merge: 0.32
  prob_fade1: 0.5
  min_fade1: 0.1
  max_fade1: 1.0
  augmentations:
    - name: add_real_noise
      prob: 0.34
      params:
        prob_fade2: 0.5
        min_fade2: 0.2
        max_fade2: 0.8
    - name: shift_horizontal
      prob: 0.6
      params:
        max_shift: 8
```

The `prob` field specifies the probability of applying each augmentation. Set `prob: 0` to disable an augmentation. The `params` field contains augmentation-specific parameters.

When `prob_simple_merge` is non-zero, there is a chance of merging two spectrograms from different classes. This teaches the model to recognize overlapping sounds. The `prob_fade1`, `min_fade1` and `max_fade1` parameters control random fading applied after augmentation.

### Practical Tips
- Start with the default augmentation settings and tune them later.
- The `add_real_noise` augmentation requires spectrograms labeled as "Noise" in your training database. These should contain background noise without target sounds.
- For small datasets, more aggressive augmentation can help. Try increasing `max_augmentations` to 2.
- Time and frequency masking (`time_mask`, `freq_mask`) are based on SpecAugment and can improve robustness.
- Use the [tune](https://github.com/jhuus/BriteKit/blob/master/command-reference.md#britekit-tune) command to optimize augmentation parameters for your specific application.
## Development Environment
These instructions have been tested in Linux only. To create a BriteKit development environment, install hatch at the user level (not in a virtual environment), and verify it's installed:
```
sudo apt install pipx -y
pipx ensurepath
pipx install hatch
hatch --version
```
Then clone the BriteKit repo and type the following inside the BriteKit directory:
```
hatch env create britekit
hatch shell
```
That will take some time to run. After that, the britekit package will be installed and you will be able to modify code and test without re-installing it. To confirm the package is available, type:
```
python -c "import britekit; print(britekit.__version__)"
```
To run the unit tests, type:
```
pytest
```
To activate the environment in future, just type `hatch shell`, which should run almost instantly. The virtual environment is managed by hatch and defined by the pyproject.toml file. If that file changes and you want to update your environment, you first need to type `exit` to leave the hatch shell if you are in it. Then type:
```
hatch env remove britekit
hatch env create britekit
hatch shell
```
The .gitignore file includes rules to ignore the data and yaml directories. If you have other inputs, outputs or scripts you'd like to keep under BriteKit but hide from git, create a _local directory and put them there.

You can run a code-check in either of the following two ways:
```
./scripts/check_code.sh
hatch run britekit:check
```
In both cases, the only warnings you should get are: "By default the bodies of untyped functions are not checked, consider using --check-untyped-defs".
