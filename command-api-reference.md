## Command API Reference
### add_cat
**Function**  
```python
add_cat(db_path: Optional[str] = None, name: str = '') -> None
```
Add a category (class group) record to the training database.

Categories are used to group related classes together in the database.
For example, you might have categories like "Birds", "Mammals", or "Insects"
that contain multiple related species classes.

Args:
- db_path (str, optional): Path to the training database. Defaults to cfg.train.train_db.
- name (str): Required name of the category to add (e.g., "Birds", "Mammals").

### add_class
**Function**  
```python
add_class(db_path: Optional[str] = None, category: str = 'default', name: Optional[str] = None, code: Optional[str] = None, alt_name: Optional[str] = None, alt_code: Optional[str] = None) -> None
```
Add a class record to the training database.

Classes represent the target species or sound categories for training and inference.
Each class must belong to a category and can have both primary and alternate names/codes.
This is typically used to add new species or sound types to the training database.

Args:
- db_path (str, optional): Path to the training database. Defaults to cfg.train.train_db.
- category (str): Name of the category this class belongs to. Defaults to "default".
- name (str): Required primary name of the class (e.g., "Common Yellowthroat").
- code (str): Required primary code for the class (e.g., "COYE").
- alt_name (str, optional): Alternate name for the class (e.g., scientific name).
- alt_code (str, optional): Alternate code for the class (e.g., scientific code).

### add_src
**Function**  
```python
add_src(db_path: Optional[str] = None, name: str = '') -> None
```
Add a source record to the training database.

Sources track where audio recordings originated from, such as "Xeno-Canto",
"Macaulay Library", "iNaturalist", or custom field recordings. This helps
maintain provenance and can be useful for data quality analysis.

Args:
- db_path (str, optional): Path to the training database. Defaults to cfg.train.train_db.
- name (str): Required name of the source to add (e.g., "Xeno-Canto", "Macaulay Library").

### add_stype
**Function**  
```python
add_stype(db_path: Optional[str] = None, name: str = '') -> None
```
Add a sound type record to the training database.

Sound types describe the nature of the audio content, such as "Song", "Call",
"Alarm", "Drumming", etc. This helps categorize different types of vocalizations
or sounds produced by the same species.

Args:
- db_path (str, optional): Path to the training database. Defaults to cfg.train.train_db.
- name (str): Required name of the sound type to add (e.g., "Song", "Call", "Alarm").

### analyze
**Function**  
```python
analyze(cfg_path: Optional[str] = None, input_path: str = '', output_path: str = '', rtype: str = 'audacity', start_seconds: float = 0, min_score: Optional[float] = None, num_threads: Optional[int] = None, overlap: Optional[float] = None, segment_len: Optional[float] = None, top: bool = False, ckpt_path: Optional[str] = None, show_progress: bool = False)
```
Run inference on audio recordings to detect and classify sounds.

This command processes audio files or directories and generates predictions
using a trained model or ensemble. The output can be saved as Audacity labels,
CSV files, or both.

Args:
- cfg_path (str): Optional path to YAML file defining config overrides.
- input_path (str): Required path to input audio file or directory containing audio files.
- output_path (str): Optional path to output directory. Defaults to input directory.
- rtype (str): Output format type. Options are "audacity", "csv", or "both". Defaults to "audacity".
- start_seconds (float): Where to start processing each recording, in seconds.
  For example, '71' and '1:11' have the same meaning, and cause the first 71 seconds to be ignored. Default = 0.
- min_score (float, optional): Confidence threshold. Predictions below this value are excluded.
- num_threads (int, optional): Number of threads to use for processing. Defaults to value from config.
- overlap (float, optional): Spectrogram overlap in seconds for sliding window analysis.
- segment_len (float, optional): Fixed segment length in seconds. For frame scores, each
    class uses 75% of its highest score and 25% of its second highest in the window.
    A lone frame keeps its score. Omit this option for variable-length labels.
- show_progress (bool): Display progress on an interactive terminal.
- top (bool): If true, show the top scores for the first spectrogram, then stop.
- ckpt_path (str, optional): Path to checkpoint file or directory, overriding ckpt_folder in config.

### analyze_db
**Function**  
```python
analyze_db(cfg_path: Optional[str] = None, db_path: Optional[str] = None, class_name: Optional[str] = None, classes_path: Optional[str] = None, spec_group: str = 'default', output_path: str = '', plot: bool = False, max_score: float = 0.95, occlude: bool = False)
```
Run inference on segments in a training database.

Running inference on a training database can be used to identify bad or difficult
training segments, or to identify classes that are likely to be mistaken for each other.

Args:
- cfg_path (str): Optional path to YAML file defining config overrides.
- db_path (str): Optional path to database to analyze. Defaults to train_db from config.
- class_name (str): Optional class name. By default, do all classes.
- classes_path (str): Optional path to CSV listing classes to process. By default, do all classes.
- spec_group (str): Spectrogram group name. Defaults to 'default'.
- output_path (str): Required path to output directory where results will be saved.
- plot (bool): If specified, plot spectrograms per class by ascending score.
- max_score (float): Save details and plot only if score less than this (default = 0.95).
- occlude (bool): If specified, run occlusion sensitivity analysis and save per-class CSVs.

### audioset
**Function**  
```python
audioset(class_name: Optional[str] = None, curated_csv_path: Optional[str] = None, output_dir: str = '', max_downloads: int = 500, sampling_rate: int = 32000, num_to_skip: int = 0, do_report: bool = False, root_dir: str = '.') -> None
```
Download audio recordings from Google AudioSet.

This command downloads audio clips from Google AudioSet, a large-scale dataset of audio events.
You can either download a curated set of recordings or search for a specific audio class.
When using --rpt flag with a class name, it generates a report on associated secondary classes
instead of downloading recordings.

Most AudioSet clips contain multiple classes (e.g., "train", "wind", "speech"). The report
shows which other classes commonly co-occur with the specified class.

Args:
- class_name (str): Optional name of the audio class to download (e.g., "train", "speech", "music").
  Either class_name or curated_csv_path is required.
- curated_csv_path (str): Optional path to CSV file containing a curated list of clips to download.
  Either class_name or curated_csv_path is required.
- output_dir (str): Required directory where downloaded recordings will be saved.
- max_downloads (int): Maximum number of recordings to download. Default is 500.
- sampling_rate (int): Output sampling rate in Hz. Default is 32000.
- num_to_skip (int): Number of initial recordings to skip. Default is 0.
- do_report (bool): If True, generate a report on associated secondary classes instead of downloading.
- root_dir (str): Directory that contains the data directory. Default is working directory.

### calibrate
**Function**  
```python
calibrate(annotations_path: str = '', label_dir: str = '', output_path: str = '', recordings_path: Optional[str] = None, cutoff: float = 0.4, coef: Optional[float] = None, inter: Optional[float] = None)
```
Calibrate model predictions using per-segment test results.

This command generates calibration plots and analysis to assess how well
model prediction scores align with actual probabilities. It compares
predicted scores against ground truth annotations to determine if the
model is overconfident or underconfident in its predictions.

The calibration process helps improve model reliability by adjusting
prediction scores to better reflect true probabilities.

Args:
- annotations_path (str): Required path to CSV file containing ground truth annotations.
- label_dir (str): Required directory containing model prediction labels (Audacity format).
  If a subdirectory of recordings directory, only the subdirectory name is needed.
- output_path (str): Required directory where calibration reports will be saved.
- recordings_path (str, optional): Directory containing audio recordings. Defaults to annotations directory.
- cutoff (float): Ignore predictions below this threshold during calibration. Default is 0.4.
- coef (float, optional): Use this coefficient for the calibration plot. If specified, inter must also be specified.
- inter (float, optional): Use this intercept for the calibration plot. If specified, coef must also be specified.

### ckpt_avg
**Function**  
```python
ckpt_avg(input_path: str = '', output_path: Optional[str] = None)
```
Average the weights of multiple model checkpoints to create an ensemble checkpoint.

This command loads multiple checkpoint files from a directory and creates a new checkpoint
with averaged weights.

Args:
- input_path (str): Required directory containing checkpoint files (*.ckpt) to average.
- output_path (str, optional): Path for the output averaged checkpoint.
    Defaults to "average.ckpt" in the input directory.

### ckpt_coreml
**Function**  
```python
ckpt_coreml(input_path: str, cfg_path: Optional[str] = None, batch_size: Optional[int] = None, precision: str = 'fp16', duration: Optional[float] = None)
```
Export a checkpoint or directory of checkpoints as Core ML packages.

Writes companion .mlpackage directories alongside the original checkpoints.
The batch limit defaults to infer.coreml_block_size. Duration defaults to
the checkpoint setting and must match the inference window.

Args:
- input_path (str): Checkpoint file or directory.
- cfg_path (str, optional): YAML configuration file.
- batch_size (int, optional): Maximum clips per Core ML call.
- precision (str): Internal compute precision, fp16 or fp32.
- duration (float, optional): Override the inference window in seconds.

### ckpt_freeze
**Function**  
```python
ckpt_freeze(input_path: str = '')
```
Freeze the backbone weights of a checkpoint to reduce file size and improve inference speed.

This command loads a PyTorch checkpoint and freezes the backbone weights, which removes
training-specific information like gradients and optimizer states. This significantly
reduces the checkpoint file size and can improve inference performance.

The original checkpoint is preserved with a ".original" extension, and the frozen
version replaces the original file. Frozen checkpoints are optimized for deployment
and inference rather than continued training.

Args:
- input_path (str): Required path to a checkpoint file, or a directory of checkpoint files, to freeze.

### ckpt_onnx
**Function**  
```python
ckpt_onnx(cfg_path: Optional[str] = None, input_path: str = '')
```
Convert a PyTorch checkpoint to ONNX format for deployment with OpenVINO.

This command converts a trained PyTorch model checkpoint to ONNX (Open Neural Network
Exchange) format, which enables deployment using Intel's OpenVINO toolkit. ONNX format
allows for optimized inference on CPU.

The conversion process creates a new ONNX file with the same base name as the input
checkpoint.

Args:
- cfg_path (str, optional): Path to YAML file defining config overrides.
- input_path (str): Required path to a checkpoint file, or a directory of checkpoint files, to convert.

### compile_location_catalog
**Function**  
```python
compile_location_catalog(input_path: str, output_path: str) -> britekit.occurrence_db.location_catalog.LocationCatalogReport
```
Compile GUI location metadata from a schema-v2 occurrence database.

### copy_class
**Function**  
```python
copy_class(src_db_path: str, dest_db_path: str, class_name: str, max_segments: int | None = None) -> None
```
Copy a class and all its associated records from one training database to another.

Copies the class record along with its category, all associated recordings (and their
sources), segments, spectrograms, and SegmentClass links. Records that already exist
in the destination database (matched by name or filename+source) are reused rather than
duplicated. The class must not already exist in the destination database.

When a limit is set, only the selected segments and their associated
recordings are copied.

Args:
- src_db_path (str): Path to the source training database.
- dest_db_path (str): Path to the destination training database.
- class_name (str): Name of the class to copy.
- max_segments (int | None): Maximum number of randomly selected segments.

### dedup_rec
**Function**  
```python
dedup_rec(cfg_path: Optional[str] = None, db_path: Optional[str] = None, class_name: str = '', delete: bool = False, spec_group: str = 'default', max_dist: float = 0.02) -> None
```
Find and optionally delete duplicate recordings in the training database.

This command scans the database for recordings of the same class that appear to be duplicates.
It uses a two-stage detection approach:
1. Compare recording durations (within 0.1 seconds tolerance)
2. Compare spectrogram embeddings of the first few spectrograms (within the specified cosine distance)

Duplicates are identified by comparing the first 3 spectrogram embeddings from each recording
using cosine distance.

Args:
- cfg_path (str, optional): Path to YAML file defining config overrides.
- db_path (str, optional): Path to the training database. Defaults to cfg.train.train_db.
- class_name (str): Required name of the class to scan for duplicates (e.g., "Common Yellowthroat").
- delete (bool): If True, remove duplicate recordings from the database. If False, only report them.
- spec_group (str): Spectrogram group name to use for embedding comparison. Defaults to "default".
- max_dist (float): Maximum cosine distance for matching spectrogram embeddings. Defaults to 0.02.

### dedup_seg
**Function**  
```python
dedup_seg(cfg_path: Optional[str] = None, db_path: Optional[str] = None, output_path: str = '', class_name: str = '', delete: bool = False, spec_group: str = 'default', threshold: float = 0.99, no_plot: bool = False) -> None
```
Find and optionally delete duplicate segments in the training database.

This command scans the database for segments of the same class that are very similar.

Args:
- cfg_path (str, optional): Path to YAML file defining config overrides.
- db_path (str, optional): Path to the training database. Defaults to cfg.train.train_db.
- output_path (str): Required path to the output directory for reports and plots.
- class_name (str): Required name of the class to scan for duplicates (e.g., "Common Yellowthroat").
- delete (bool): If True, remove duplicate segments from the database. If False, only report them.
- spec_group (str): Spectrogram group name to use for embedding comparison. Defaults to "default".
- threshold (float): Treat as duplicates if cosine similarity >= threshold (default = 0.99).
- no_plot (bool): If specified, do not plot spectrograms.

### del_cat
**Function**  
```python
del_cat(db_path: Optional[str] = None, name: Optional[str] = None) -> None
```
Delete a category and all its associated data from the training database.

This command performs a cascading delete that removes the category, all its classes,
all recordings belonging to those classes, and all spectrograms from those recordings.
This is a destructive operation that cannot be undone.

Args:
- db_path (str, optional): Path to the training database. Defaults to cfg.train.train_db.
- name (str): Required name of the category to delete (e.g., "Birds", "Mammals").

### del_class
**Function**  
```python
del_class(db_path: Optional[str] = None, name: Optional[str] = None) -> None
```
Delete a class and all its associated data from the training database.

This command removes the class, all recordings belonging to that class, and all
spectrograms from those recordings. This is a destructive operation that cannot
be undone and will affect any training data associated with this class.

Args:
- db_path (str, optional): Path to the training database. Defaults to cfg.train.train_db.
- name (str): Required name of the class to delete (e.g., "Common Yellowthroat").

### del_rec
**Function**  
```python
del_rec(db_path: Optional[str] = None, file_name: Optional[str] = None) -> None
```
Delete a recording and all its spectrograms from the training database.

This command removes a specific audio recording and all spectrograms that were
extracted from it.

Args:
- db_path (str, optional): Path to the training database. Defaults to cfg.train.train_db.
- file_name (str): Required name of the recording file to delete (e.g., "XC123456.mp3").

### del_seg
**Function**  
```python
del_seg(db_path: Optional[str] = None, class_name: Optional[str] = None, csv_path: Optional[str] = None, dir_path: Optional[str] = None) -> None
```
Delete segments that correspond to images in a given directory.

This command parses image filenames to identify and delete corresponding segments
from the database. Images are typically generated by the plot-db or search commands,
and their filenames contain the recording name and time offset.

This is useful for removal of segments based on visual inspection of plots,
allowing you to remove low-quality or incorrectly labeled segments.
Exactly one of the csv_path and dir_path arguments must be specified.

Args:
- db_path (str, optional): Path to the training database. Defaults to cfg.train.train_db.
- class_name (str): Required name of the class whose segments should be considered for deletion.
- csv_path (str, optional): Path to CSV file containing two columns (recording and offset) to identify segments to delete.
  Exactly one of csv_path or dir_path is required.
- dir_path (str, optional): Path to directory containing spectrogram image files.
  Exactly one of csv_path or dir_path is required.

### del_sgroup
**Function**  
```python
del_sgroup(db_path: Optional[str] = None, name: Optional[str] = None) -> None
```
Delete a spectrogram group and all its spectrogram values from the training database.

Spectrogram groups organize spectrograms by processing parameters or extraction method.
This command removes the entire group and all spectrograms within it.

Args:
- db_path (str, optional): Path to the training database. Defaults to cfg.train.train_db.
- name (str): Required name of the spectrogram group to delete (e.g., "default", "augmented").

### del_src
**Function**  
```python
del_src(db_path: Optional[str] = None, name: Optional[str] = None) -> None
```
Delete a recording source and all its associated data from the training database.

This command performs a cascading delete that removes the source, all recordings
from that source, and all spectrograms from those recordings. This is useful for
removing entire datasets from a specific source (e.g., removing all Xeno-Canto data).

Args:
- db_path (str, optional): Path to the training database. Defaults to cfg.train.train_db.
- name (str): Required name of the source to delete (e.g., "Xeno-Canto", "Macaulay Library").

### del_stype
**Function**  
```python
del_stype(db_path: Optional[str] = None, name: Optional[str] = None) -> None
```
Delete a sound type from the training database.

This command removes a sound type definition but preserves the spectrograms that were
labeled with this sound type. The spectrograms will have their soundtype_id field set
to null, effectively removing the sound type classification while keeping the audio data.

Args:
- db_path (str, optional): Path to the training database. Defaults to cfg.train.train_db.
- name (str): Required name of the sound type to delete (e.g., "Song", "Call", "Alarm").

### embed
**Function**  
```python
embed(cfg_path: Optional[str] = None, db_path: Optional[str] = None, class_name: Optional[str] = None, spec_group: str = 'default') -> None
```
Generate embeddings for spectrograms and insert them into the database.

This command uses a trained model to generate embeddings (feature vectors) for spectrograms
in the training database. These embeddings can be used for similarity search and other
downstream tasks. The embeddings are compressed and stored in the database.

Args:
- cfg_path (str, optional): Path to YAML file defining config overrides.
- db_path (str, optional): Path to the training database. Defaults to cfg.train.train_db.
- class_name (str, optional): Name of a specific class to process. If omitted, processes all classes.
- spec_group (str): Spectrogram group name to process. Defaults to 'default'.

### ensemble
**Function**  
```python
ensemble(cfg_path: Optional[str] = None, ckpt_dir: str = '', ensemble_size: int = 3, num_tries: int = 100, metric: str = 'micro_roc', annotations_path: str = '', recordings_path: Optional[str] = None, save_dir: Optional[str] = None, greedy: bool = False) -> None
```
Find the best ensemble of a given size from a group of checkpoints.

Given a directory containing checkpoints, and an ensemble size (default=3), select random
ensembles of the given size and test each one to identify the best ensemble.

Args:
- cfg_path (str, optional): Path to YAML file defining config overrides.
- ckpt_dir (str): Required path to directory containing checkpoints.
- ensemble_size (int): Number of checkpoints in ensemble (default=3).
- num_tries (int): Maximum number of ensembles to try (default=100).
- metric (str): Metric to use to compare ensembles (default=micro_roc).
- annotations_path (str): Required path to CSV file containing ground truth annotations.
- recordings_path (str, optional): Directory containing audio recordings. Defaults to annotations directory.
- save_dir (str, optional): Directory to copy ensemble into.
- greedy (bool): If true, use a greedy algorithm.

### export_training
**Function**  
```python
export_training(cfg_path: Optional[str] = None, classes_path: Optional[str] = None, db_path: Optional[str] = None, output_path: Optional[str] = None, root_dir: str = '', max_per_class: Optional[int] = None, spec_group: Optional[str] = None) -> None
```
Export database spectrograms to an indexed training store.

Writes original compressed spectrograms incrementally into a new directory,
with memory-mappable indexes and labels. Only selection metadata is held in
RAM. The directory must not exist; incomplete exports are not published.
Use its path as train.training_data when training.

Args:
- cfg_path (str, optional): Path to YAML file defining config overrides.
- classes_path (str, optional): Path to CSV file containing class names to include.
    If omitted, includes all classes in the database.
- db_path (str, optional): Path to the training database. Defaults to cfg.train.train_db.
- output_path (str, optional): Output indexed-store directory. Defaults to "data/training".
- root_dir (str, optional): Root directory containing data directory. Defaults to working directory.
- max_per_class (int, optional): Maximum number of spectrograms to include per class.
- spec_group (str, optional): Spectrogram group name to extract from. Defaults to 'default'.

### extract_all
**Function**  
```python
extract_all(cfg_path: Optional[str] = None, db_path: Optional[str] = None, cat_name: Optional[str] = None, class_code: Optional[str] = None, class_name: str = '', dir_path: str = '', max_spec: Optional[int] = None, max_rec: Optional[int] = None, overlap: Optional[float] = None, src_name: Optional[str] = None, spec_group: Optional[str] = None, include_existing: bool = False, randomize: bool = False) -> None
```
Extract all spectrograms from audio recordings and insert them into the training database.

This command processes all audio files in a directory and extracts spectrograms using
sliding windows with optional overlap. The spectrograms are then inserted into the
training database for use in model training. If the specified class doesn't exist,
it will be automatically created.

Args:
- cfg_path (str, optional): Path to YAML file defining config overrides.
- db_path (str, optional): Path to the training database. Defaults to cfg.train.train_db.
- cat_name (str, optional): Category name for new class creation (e.g., "bird"). Defaults to "default".
- class_code (str, optional): Class code for new class creation (e.g., "COYE").
- class_name (str): Required name of the class for the recordings (e.g., "Common Yellowthroat").
- dir_path (str): Required path to directory containing audio recordings to process.
- max_spec (int, optional): Maximum number of spectrograms to extract per recording. If the
  recording would yield more, they are sampled evenly, or randomly with randomize enabled.
- max_rec (int, optional): Maximum number of recordings to process.
- overlap (float, optional): Spectrogram overlap in seconds. Defaults to config value.
- src_name (str, optional): Source name for the recordings (e.g., "Xeno-Canto"). Defaults to "default".
- spec_group (str, optional): Spectrogram group name for organizing extractions. Defaults to "default".
- include_existing (bool): Also extract new offsets from recordings already in the database.
- randomize (bool): Randomize recording selection and spectrogram offsets.

### extract_by_csv
**Function**  
```python
extract_by_csv(cfg_path: Optional[str] = None, db_path: Optional[str] = None, cat_name: Optional[str] = None, class_code: Optional[str] = None, class_name: str = '', rec_dir: str = '', csv_path: str = '', dest_dir: Optional[str] = None, src_name: Optional[str] = None, spec_group: Optional[str] = None, *, optimize: bool = True, workers: int = 1) -> None
```
Extract spectrograms that correspond to rows in a CSV file.

This command parses a CSV file to identify the corresponding audio
segments and extracts those spectrograms from the original recordings.
This is useful when you have pre-selected spectrograms (e.g., from manual review
or search results) and want to extract only those specific segments. The CSV file
needs two columns: recording and offset, where recording is the stem of the
recording file name (e.g. XC12345) and offset is the offset in seconds from the
start of the recording.

Args:
- cfg_path (str, optional): Path to YAML file defining config overrides.
- db_path (str, optional): Path to the training database. Defaults to cfg.train.train_db.
- cat_name (str, optional): Category name for new class creation (e.g., "bird"). Defaults to "default".
- class_code (str, optional): Class code for new class creation (e.g., "COYE").
- class_name (str): Required name of the class for the recordings (e.g., "Common Yellowthroat").
- rec_dir (str): Required path to directory containing the original audio recordings.
- csv_path (str): Required path to CSV file containing two columns (recording and offset) to identify segments to extract.
- dest_dir (str, optional): If specified, copy used recordings to this directory.
- src_name (str, optional): Source name for the recordings (e.g., "Xeno-Canto"). Defaults to "default".
- spec_group (str, optional): Spectrogram group name for organizing extractions. Defaults to "default".
- optimize (bool): Run database optimization after extraction. Defaults to True.
- workers (int): Number of parallel audio preparation workers. Defaults to 1.

### extract_by_image
**Function**  
```python
extract_by_image(cfg_path: Optional[str] = None, db_path: Optional[str] = None, cat_name: Optional[str] = None, class_code: Optional[str] = None, class_name: str = '', rec_dir: str = '', spec_dir: str = '', dest_dir: Optional[str] = None, src_name: Optional[str] = None, spec_group: Optional[str] = None) -> None
```
Extract spectrograms that correspond to existing spectrogram images.

This command parses spectrogram image filenames to identify the corresponding audio
segments and extracts those specific spectrograms from the original recordings.
This is useful when you have pre-selected spectrograms (e.g., from manual review
or search results) and want to extract only those specific segments.

The images contain metadata in their filenames (recording name and time offset)
that allows the command to locate and extract the corresponding audio segments.

Args:
- cfg_path (str, optional): Path to YAML file defining config overrides.
- db_path (str, optional): Path to the training database. Defaults to cfg.train.train_db.
- cat_name (str, optional): Category name for new class creation (e.g., "bird"). Defaults to "default".
- class_code (str, optional): Class code for new class creation (e.g., "COYE").
- class_name (str): Required name of the class for the recordings (e.g., "Common Yellowthroat").
- rec_dir (str): Required path to directory containing the original audio recordings.
- spec_dir (str): Required path to directory containing spectrogram image files.
- dest_dir (str, optional): If specified, copy used recordings to this directory.
- src_name (str, optional): Source name for the recordings (e.g., "Xeno-Canto"). Defaults to "default".
- spec_group (str, optional): Spectrogram group name for organizing extractions. Defaults to "default".

### find_lr
**Function**  
```python
find_lr(cfg_path: str, num_batches: int)
```
Find an optimal learning rate for model training using the learning rate finder.

This command runs a learning rate finder that tests a range of learning rates
on a small number of training batches to determine the optimal learning rate.
It generates a plot showing loss vs. learning rate and suggests the best rate
based on the steepest negative gradient in the loss curve.

The suggested learning rate helps ensure stable and efficient training by
avoiding rates that are too high (causing instability) or too low (slow convergence).

Args:
- cfg_path (str, optional): Path to YAML file defining config overrides.
    If not specified, uses default configuration.
- num_batches (int): Number of training batches to analyze for learning rate finding.
    Default is 100. Higher values provide more accurate results but take longer.

### inat
**Function**  
```python
inat(name: str = '', output_dir: str = '', max_downloads: int = 500, no_prefix: bool = False, include_unverified: bool = False, workers: int = 4) -> None
```
Download audio recordings from iNaturalist observations.

This command searches iNaturalist for observations of a specified species that contain
audio recordings. It downloads the audio files and creates a CSV file mapping the
downloaded files to their iNaturalist observation URLs for reference.

Observations with "needs_id" quality are excluded unless explicitly requested.
The command respects the maximum download limit and can optionally add filename prefixes.

Args:
- name (str): Required species name to search for (e.g., "Common Yellowthroat", "Geothlypis trichas").
- output_dir (str): Required directory where downloaded recordings will be saved.
- max_downloads (int): Maximum total matching recordings, including existing valid files. Default is 500; zero or negative means unlimited.
- no_prefix (bool): If True, skip adding "N" prefix to filenames. Default adds prefix.
- include_unverified (bool): If true, include recordings that have not been verified. By default they are excluded.
- workers (int): Concurrent audio downloads. Default is 4; use 1 for sequential downloads.

### init
**Function**  
```python
init(dest: Optional[pathlib.Path] = None) -> None
```
Setup default BriteKit directory structure and copy packaged sample files.

This command copies files from the built-in `britekit.install` package
(kept alongside the library code) into a folder you specify, and creates
a default directory structure.

Args:
- dest (Path, optional): Directory to copy files into. Defaults to working directory. Subdirectories are created as needed.

Examples:
    britekit init --dest .

### migrate_occurrence
**Function**  
```python
migrate_occurrence(input_path: str, output_path: str, metadata_path: str) -> britekit.occurrence_db.occurrence_migration.OccurrenceMigrationReport
```
Migrate an occurrence database from schema v1 to schema v2.

Args:
- input_path: Existing schema-v1 occurrence database.
- output_path: New schema-v2 database to create.
- metadata_path: JSON file defining parent areas and level labels.

### pickle_frame
**Function**  
```python
pickle_frame(input_dir: str, output_path: str, cfg_path: Optional[str] = None, alpha: float = 0.04, csv_dir: Optional[str] = None, names_path: Optional[str] = None, pad: int = 1) -> None
```
Create a frame-label pickle from analyze-db occlusion sensitivity CSVs.

For each segment, uses occlusion-sensitivity scores produced by the analyze-db
--occlude flag to determine which spectrogram frames contain the target class.
The number of frames is derived from cfg.audio.spec_duration * cfg.train.sed_fps.

Args:
- input_dir (str): Directory containing per-class CSV files from analyze-db --occlude.
- output_path (str): Output pickle file path.
- cfg_path (str, optional): Path to YAML file defining config overrides.
- alpha (float, optional): Score drop threshold as a fraction of the original score
    (default 0.04). Lower values are more conservative (wider active regions).
- csv_dir (str, optional): Directory for per-class output CSVs with frame labels.
- names_path (str, optional): Path to a text file listing CSV filenames (one per line)
    to process. Default is all CSV files in the input directory.
- pad (int, optional): Number of extra frame labels to add on each side of the active
    region (default 1). Padding is clamped to the segment boundary, so a region that
    already starts at frame 0 will only be extended on the right, and vice versa.

### pickle_frame_infer
**Function**  
```python
pickle_frame_infer(train_pickle_path: str, checkpoint_path: str, output_path: str, cfg_path: Optional[str] = None, batch_size: int = 256, full_segment_classes: Optional[list[str]] = None) -> None
```
Generate soft frame labels using a checkpoint or ensemble.

Read the spectrograms, segment IDs and class labels from a training pickle.
For each segment, average the checkpoints' uncalibrated frame probabilities
for its labeled class. Save the same dictionary as pickle-frame:
{segment_id: float32 array of shape (num_frames,)}. No thresholding, padding,
normalization by peak score, or filling of gaps is applied, except for the
full-segment override below.

For segments labeled with a class in full_segment_classes, replace the entire
curve with ones. Names must exactly match class_names in the training pickle;
unknown names are errors. This can be used for classes such as Noise, Insects
and Other when their temporal localization is not needed. Other segments
retain their inferred probabilities. No classes are overridden by default.

Every segment must have exactly one class label. Checkpoints must provide
SED frame outputs, cover the training classes, and share the source frontend,
segment duration and sed_fps. Class order may differ; classes are matched by
code. Each checkpoint supplies its own linear-to-dB preprocessing settings.
The training pickle must contain features from the same frontend used to
train the checkpoints; it does not contain metadata to verify this fully.

Set train.frame_labels to the output file for subsequent training,
with audio.spec_duration and train.sed_fps matching the checkpoints. Existing
segment labels are retained. This does not require teacher_targets.
The inference device is selected automatically, as for analyze.

Args:
- train_pickle_path (str): Training pickle containing spectrograms and stable segment IDs.
- checkpoint_path (str): SED checkpoint or directory of ensemble checkpoints.
- output_path (str): Output frame-label pickle, compatible with pickle-frame.
- cfg_path (str, optional): YAML configuration overrides; checkpoint audio settings take precedence.
- batch_size (int): Number of spectrograms per inference batch.
- full_segment_classes (list[str], optional): Class names whose labeled segments receive all-one frame labels.

### pickle_occurrence
**Function**  
```python
pickle_occurrence(cfg_path: Optional[str] = None, db_path: Optional[str] = None, output_path: Optional[str] = None, root_dir: str = '') -> None
```
Convert an occurrence database to a pickle file for use in inference.

Args:
- cfg_path (str, optional): Path to YAML file defining config overrides.
- db_path (str, optional): Path to the occurrence database. Defaults to "data/occurrence.db".
- output_path (str, optional): Output pickle file path. Defaults to "data/occurrence.pkl".
- root_dir (str, optional): Root directory containing data directory. Defaults to working directory.

### pickle_train
**Function**  
```python
pickle_train(*args, **kwargs) -> None
```
Deprecated alias for export_training; writes an indexed store directory.

### plot_by_csv
**Function**  
```python
plot_by_csv(rec_dir: str, csv_path: str, output_path: str, cfg_path: Optional[str] = None, ndims: bool = False, power: Optional[float] = None)
```
Plot the recording segments listed in an extract-by-csv file.

Each row supplies a recording filename or stem and a start offset in seconds.
Write one JPEG per distinct recording and offset using the configured segment
duration and spectrogram settings. Use full filenames for ambiguous stems.

### plot_db
**Function**  
```python
plot_db(cfg_path: Optional[str] = None, class_name: str = '', db_path: Optional[str] = None, ndims: bool = False, max_count: Optional[float] = None, output_path: str = '', prefix: Optional[str] = None, power: Optional[float] = 1.0, spec_group: Optional[str] = None, augment: bool = False, vmin: Optional[float] = None, vmax: Optional[float] = None, sound_type: Optional[str] = None)
```
Plot spectrograms from a training database for a specific class.

This command extracts spectrograms from the training database for a given class and
saves them as JPEG images. It can filter recordings by filename prefix and limit the
number of spectrograms plotted.

Args:
- cfg_path (str, optional): Path to YAML file defining config overrides.
- class_name (str): Required name of the class to plot spectrograms for (e.g., "Common Yellowthroat").
- db_path (str, optional): Path to the training database. Defaults to cfg.train.train_db.
- ndims (bool): If True, do not show time and frequency dimensions on the spectrogram plots.
- max_count (int, optional): Maximum number of spectrograms to plot. If omitted, plots all available.
- output_path (str): Required directory where spectrogram images will be saved.
- prefix (str, optional): Only include recordings that start with this filename prefix.
- power (float, optional): Raise spectrograms to this power for visualization. Lower values show more detail.
- spec_group (str, optional): Spectrogram group name to plot from. Defaults to "default".
- augment (bool): If True, apply the configured augmentation pipeline before plotting.
- vmin, vmax (float, optional): Fixed color limits for comparisons.
- sound_type (str, optional): Only plot this sound type for the selected class (e.g., song, call, unknown).

### plot_dir
**Function**  
```python
plot_dir(cfg_path: Optional[str] = None, ndims: bool = False, input_path: str = '', output_path: str = '', all: bool = False, overlap: float = 0.0, power: float = 1.0, csv_path: Optional[str] = None)
```
Plot spectrograms for all audio recordings in a directory.

This command processes all audio files in a directory and generates spectrogram images.
It can either plot each recording as a single spectrogram or break recordings into
overlapping segments.

Args:
- cfg_path (str, optional): Path to YAML file defining config overrides.
- ndims (bool): If True, do not show time and frequency dimensions on the spectrogram plots.
- input_path (str): Required directory containing audio recordings to process.
- output_path (str): Required directory where spectrogram images will be saved.
- all (bool): If True, plot each recording as one spectrogram. If False, break into segments.
- overlap (float): Spectrogram overlap in seconds when breaking recordings into segments. Default is 0.
- power (float): Raise spectrograms to this power for visualization. Lower values show more detail. Default is 1.0.
- csv_path (str, optional): Path to CSV file with 'recording' and 'offset' columns. If specified, only plot the segments identified in the CSV.

### plot_frame
**Function**  
```python
plot_frame(frame_pickle_path: str, output_path: str, train_pickle_path: Optional[str] = None, cfg_path: Optional[str] = None, baseline_path: Optional[str] = None, per_class: int = 5, seed: int = 42) -> None
```
Save a fixed sample of spectrograms and soft frame labels for inspection.

On the first run, supply --train-pickle and --cfg describing its audio settings
and sed_fps. Sample up to per_class examples per class without using confidence
scores, preferring different recordings. Save a self-contained review directory:
selection.json (IDs/settings), sample.pkl (selected training spectrograms),
labels.pkl (selected frame labels in pickle-frame format), and an HTML gallery.

For the next round, supply --baseline with that directory and the new frame
pickle. Reuse the exact sample and saved display settings, overlaying old and
new labels. No training pickle or config is needed. Missing IDs or different
frame lengths are errors; examples are never silently replaced or resampled.
Output directories must be new to preserve earlier inspection results.

Args:
- frame_pickle_path (str): Frame-label pickle from pickle-frame-infer or pickle-frame.
- output_path (str): New directory for the review bundle and plots.
- train_pickle_path (str, optional): Training spectrogram pickle for the initial sample.
- cfg_path (str, optional): YAML for the initial spectrogram display and frame grid.
- baseline_path (str, optional): Previous plot-frame output directory to compare with.
- per_class (int): Initial sample size per class (default 5).
- seed (int): Initial sampling seed (default 42).

### plot_occlude
**Function**  
```python
plot_occlude(input_path: str, output_path: str, cfg_path: Optional[str] = None, db_path: Optional[str] = None, alpha: float = 0.1, pad: int = 0, spec_group: str = 'default', rec: Optional[str] = None)
```
Plot spectrograms with occlusion-derived frame labels.

Given a CSV generated by analyze-db --occlude, this command computes the same
frame labels as pickle-frame and saves one spectrogram image per CSV row. Frames
labelled 1 are highlighted in orange; frames labelled 0 are shaded blue.

Args:
- input_path (str): CSV file generated by analyze-db --occlude.
- output_path (str): Directory where spectrogram images will be saved.
- cfg_path (str, optional): Path to YAML file defining config overrides.
- db_path (str, optional): Path to the training database. Defaults to cfg.train.train_db.
- alpha (float, optional): Score drop threshold as a fraction of the original score
    (default 0.1). Lower values are more conservative (wider active regions).
- pad (int, optional): Number of extra frame labels to add on each side of the active
    region (default 0). Clamped to segment boundaries.
- spec_group (str, optional): Spectrogram group name. Defaults to 'default'.
- rec (str, optional): Recording filename to plot. If specified, only segments from
    this recording are processed.

### plot_rec
**Function**  
```python
plot_rec(cfg_path: Optional[str] = None, ndims: bool = False, input_path: str = '', output_path: str = '', all: bool = False, overlap: float = 0.0, power: Optional[float] = None)
```
Plot spectrograms for a specific audio recording.

This command processes a single audio file and generates spectrogram images.
It can either plot the entire recording as one spectrogram or break it into
overlapping segments.

Args:
- cfg_path (str, optional): Path to YAML file defining config overrides.
- ndims (bool): If True, do not show time and frequency dimensions on the spectrogram plots.
- input_path (str): Required path to the audio recording file to process.
- output_path (str): Required directory where spectrogram images will be saved.
- all (bool): If True, plot the entire recording as one spectrogram. If False, break into segments.
- overlap (float): Spectrogram overlap in seconds when breaking the recording into segments. Default is 0.
- power (float, optional): Raise spectrograms to this power for visualization. Lower values show more detail.

### plot_test
**Function**  
```python
plot_test(cfg_path: Optional[str] = None, ndims: bool = False, annotations_path: str = '', output_path: str = '', class_name: Optional[str] = None, power: Optional[float] = None)
```
Plot spectrograms for a class or all classes based on test annotations.

Given a test annotations CSV file, for each selected class, plot a spectrogram at
each segment where the class is present. Optionally restrict to a given class.
If all classes, create an output directory per class.

Args:
- cfg_path (str, optional): Path to YAML file defining config overrides.
- ndims (bool): If True, do not show time and frequency dimensions on the spectrogram plots.
- annotations_path (str): Required path to the annotations CSV. The recordings should be in the same directory.
- output_path (str): Required directory where spectrogram images will be saved.
- class_name (str, optional): Optional class name. If omitted, do all annotated classes.
- power (float, optional): Raise spectrograms to this power for visualization. Lower values show more detail.

### prototype_export
**Function**  
```python
prototype_export(train_pickle_path: str, checkpoint_path: str, output_path: str, top_k: int = 5, batch_size: int = 16, device: Optional[str] = None) -> None
```
Save prototype vectors, readout weights and top matching examples.

Search all supplied examples, without augmentation or a same-species filter,
so spurious matches remain visible. The pickle must use the checkpoint's
frontend and class ordering. Activation locations are feature-map cells,
not exact event boundaries or receptive-field bounds.

### reextract
**Function**  
```python
reextract(cfg_path: Optional[str] = None, db_path: Optional[str] = None, class_name: Optional[str] = None, classes_path: Optional[str] = None, offset: float = 0.0, check: bool = False, spec_group: str = 'default')
```
Re-generate spectrograms from audio recordings and update the training database.

This command extracts spectrograms from audio recordings and imports them into the training database.
It can process all classes in the database or specific classes specified by name or CSV file.
If the specified spectrogram group already exists, it will be deleted and recreated.

In check mode, it only verifies that all required audio files are accessible without
updating the database.

Args:
- cfg_path (str, optional): Path to YAML file defining config overrides.
- db_path (str, optional): Path to the training database. Defaults to cfg.train.training_db.
- class_name (str, optional): Name of a specific class to reextract. If omitted, processes all classes.
- classes_path (str, optional): Path to CSV file listing classes to reextract. Alternative to class_name.
- offset (float): Add to spectrogram offsets. Used when changing the spectrogram duration. Default is 0.
- check (bool): If True, only check that all recording paths are accessible without updating database.
- spec_group (str): Spectrogram group name for storing the extracted spectrograms. Defaults to 'default'.

### rpt_ann
**Function**  
```python
rpt_ann(annotations_path: str = '', output_path: str = '')
```
Summarize per-segment annotations from a test dataset.

This command reads annotation data from a CSV file and generates summary reports
showing the total duration and number of distinct recordings for each class,
along with per-recording duration breakdowns.

Args:
- annotations_path (str): Required path to CSV file containing per-segment annotations.
- output_path (str): Required directory where summary reports will be saved.

### rpt_db
**Function**  
```python
rpt_db(cfg_path: Optional[str] = None, db_path: Optional[str] = None, output_path: str = '')
```
Generate a comprehensive summary report of the training database.

This command analyzes the training database and generates detailed reports
about class distributions, spectrogram groups, and data organization.
The reports help understand the composition and quality of training data
and can be used for data management and quality control.

Args:
- cfg_path (str, optional): Path to YAML file defining config overrides.
- db_path (str, optional): Path to the training database. Defaults to cfg.train.train_db.
- output_path (str): Required directory where database reports will be saved.

### rpt_epochs
**Function**  
```python
rpt_epochs(cfg_path: Optional[str] = '', input_path: str = '', annotations_path: str = '', output_path: str = '')
```
Given a checkpoint directory and a test, run every checkpoint against the test
and measure the micro-averaged PR-AUC and ROC-AUC scores, and then plot them.
This is useful to determine the number of training epochs needed.

Args:
- cfg_path (str, optional): Path to YAML file defining config overrides.
- input_path (str): Required checkpoint directory generated by training.
- annotations_path (str): Required path to CSV file containing ground truth annotations.
- output_path (str): Required directory where the graph image and CSV will be saved.

### rpt_iou
**Function**  
```python
rpt_iou(cfg_path: Optional[str] = None, annotations_path: str = '', label_dir: str = '', output_path: str = '', start: float = 0.0, end: float = 1.0, incr: float = 0.01, t1: float = 0.6, t2: float = 0.8)
```
Measure temporal localization quality using Intersection-over-Union (IoU).

Computes IoU between predicted labels and ground-truth annotations across a
range of score thresholds. Annotations may be incomplete: if a class is annotated
in a recording, all occurrences of that class are annotated, but other classes
may be present without annotation. Only annotated (recording, class) pairs are scored.

For each threshold, overlapping annotations and labels are grouped into connected
components. Each component yields one IoU score (intersection / union of the
combined intervals). Isolated annotations and isolated labels each score 0.
The total IoU is the mean of all scores.

Held-out IoU selects a threshold for each recording using all other recordings.
It maximizes mean component IoU over distinct scores from annotated pairs in
those recordings, choosing the highest threshold on ties. The report pools
all held-out components and lists each cutoff and score in recordings.csv.
At least two annotated recordings must have scores. Export scores with -m 0
to include the full range. Only threshold selection is cross-validated.

Maximum IoU, its optimal threshold (lowest on ties), and IoU AUC use the
configured threshold grid. The grid does not limit held-out selection.

Args:
- cfg_path (str, optional): Path to YAML file defining config overrides.
- annotations_path (str): Required path to CSV file containing ground truth annotations.
- label_dir (str): Required directory containing inference output (CSV or Audacity labels).
- output_path (str): Required directory where reports will be saved.
- start (float): Lowest threshold on the reporting grid (default 0.0).
- end (float): Highest threshold on the reporting grid (default 1.0).
- incr (float): Reporting grid increment (default 0.01).
- t1 (float): First fixed threshold to report in summary and recordings.csv (default 0.6).
- t2 (float): Second fixed threshold to report in summary and recordings.csv (default 0.8).

### rpt_labels
**Function**  
```python
rpt_labels(label_dir: str = '', output_path: str = '', min_score: Optional[float] = None)
```
Summarize the output of an inference run.

This command processes inference results (from CSV files or Audacity labels)
and generates summary reports showing the total duration of detections
per class and per recording. It filters results by confidence threshold
and removes overlapping detections to provide clean statistics.

The reports help understand model performance and detection patterns
across different recordings and classes.

Args:
- label_dir (str): Required directory containing inference output (CSV or Audacity labels).
- output_path (str): Required directory where summary reports will be saved.
- min_score (float, optional): Ignore detections below this confidence threshold.

### rpt_test
**Function**  
```python
rpt_test(cfg_path: Optional[str] = None, granularity: str = 'segment', annotations_path: str = '', label_dir: str = '', output_path: str = '', recordings_path: Optional[str] = None, min_score: Optional[float] = None, block_size: int = 60, precision: float = 0.95, save_matrices: bool = True, min_segments: Optional[int] = None)
```
Generate comprehensive test metrics and reports comparing model predictions to ground truth.

This command evaluates model performance by comparing inference results against
ground truth annotations. It supports three granularity levels:
- "recording": Evaluate at the recording level (presence/absence)
- "block": Evaluate at the block level (presence/absence per block)
- "segment": Evaluate at the segment level (detailed temporal alignment)

The command generates detailed performance metrics including precision, recall,
F1 scores, and various visualization plots to help understand model behavior.

The pr_per_threshold_combined CSV and PNG average annotated macro and trained
micro metrics at each shared score. The summary gives the lowest threshold
meeting each combined precision target, its recall and class coverage.
Annotated classes with no predictions count toward recall only.

Args:
- cfg_path (str, optional): Path to YAML file defining config overrides.
- granularity (str): Evaluation granularity ("recording", "block", or "segment"). Default is "segment".
- annotations_path (str): Required path to CSV file containing ground truth annotations.
- label_dir (str): Required directory containing model prediction labels (Audacity format).
- output_path (str): Required directory where test reports will be saved.
- recordings_path (str, optional): Directory containing audio recordings. Defaults to annotations directory.
- min_score (float, optional): Provide detailed reports for this confidence threshold.
- block_size (int, optional): block_size in seconds (default=60).
- precision (float): For recording granularity, report true positive seconds at this precision. Default is 0.95.
- min_segments (int, optional): Minimum positive segments per class for macro PR-AUC, its combined score, and the macro component of PW-AUC. Segment tests only. Defaults to all annotated classes.
- save_matrices (bool): Write intermediate y_true/y_pred matrix CSVs for segment tests. Default is True.

### search
**Function**  
```python
search(cfg_path: Optional[str] = None, db_path: Optional[str] = None, class_name: str = '', max_dist: float = 0.5, exp: float = 0.5, num_to_plot: int = 200, output_path: str = '', input_path: str = '', offset: float = 0.0, exclude_db: Optional[str] = None, class_name2: Optional[str] = None, spec_group: str = 'default', show_dims: bool = False)
```
Search a database for spectrograms similar to a specified one.

This command extracts a spectrogram from a given audio file at a specified offset,
then searches through a database of spectrograms to find the most similar ones
based on embedding similarity. Results are plotted and saved to the output directory.

Args:
- cfg_path (str, optional): Path to YAML file defining config overrides.
- db_path (str, optional): Path to the training database containing spectrograms to search. Defaults to cfg.train.train_db.
- class_name (str): Required name of the class/species to search within the database.
- max_dist (float): Maximum distance threshold. Results with distance greater than this are excluded. Default is 0.5.
- exp (float): Exponent to raise spectrograms to for visualization (shows background sounds). Default is 0.5.
- num_to_plot (int): Maximum number of similar spectrograms to plot and save. Default is 200.
- output_path (str): Required directory where search results and plots will be saved.
- input_path (str): Required path to the audio file containing the target spectrogram.
- offset (float): Time offset in seconds where the target spectrogram is extracted. Default is 0.
- exclude_db (str, optional): Path to an exclusion database. Spectrograms in this database are excluded from results.
- class_name2 (str, optional): Class name in the exclusion database. Defaults to the search class name.
- spec_group (str): Spectrogram group name in the database. Defaults to 'default'.

### teacher_targets
**Function**  
```python
teacher_targets(train_pickle_path: str, checkpoint_path: str, output_path: str, cfg_path: Optional[str] = None, batch_size: int = 256, device: Optional[str] = None, classes_path: Optional[str] = None, code_mapping: Optional[dict[str, str]] = None, hard: Optional[float] = None, clip: float = 0.0) -> None
```
Generate segment and frame targets from a checkpoint or ensemble.

The input is an indexed training store or a legacy training pickle with stable segment IDs.
Stored spectrograms must match the teachers' source representation. Linear
features are converted to dB per teacher when its checkpoint requests it,
using its power, top_db, and db_power settings, without training augmentation.
Each checkpoint must cover the store classes. Outputs are selected in store order.
For an ensemble directory, probabilities are averaged across all checkpoints.
Targets are written batch by batch into a new indexed store directory.
Segment arrays use float32; optional SED frame arrays use float16.
The output directory must not already exist. Calibration and application-level
filtering are not applied. The manifest reports peak exported scores on labeled
positives when training labels are supplied.

Args:
- train_pickle_path (str): Path to an indexed training store or legacy training pickle.
- checkpoint_path (str): Path to a teacher checkpoint or ensemble directory.
- output_path (str): New output directory for the indexed teacher-target store.
- cfg_path (str, optional): Path to YAML configuration overrides.
- batch_size (int): Number of spectrograms per inference batch.
- device (str, optional): Inference device, such as cpu, cuda, or mps.
- classes_path (str, optional): CSV with a Code column matching the training
  pickle's class set. Select and reorder each teacher's outputs to the
  training pickle's class order. Teachers may contain additional classes.
- hard (float, optional): Threshold ensemble probabilities at this value in [0, 1].
  Omit to retain soft probabilities.
- clip (float): Zero final segment and frame scores at or below this value.
- code_mapping (dict, optional): Map checkpoint codes to training codes,
  for example {"BADO": "BAOW"}. Output codes retain the training names.

### train
**Function**  
```python
train(cfg_path: Optional[str] = None, prefix: Optional[str] = None, seed: Optional[int] = None, frame_labels: Optional[str] = None, teacher_targets: Optional[str] = None)
```
Train a bioacoustic recognition model using the specified configuration.

This command initiates the complete training pipeline for a bioacoustic model.
It loads training data from a pickle or indexed store, configures the model architecture,
and runs the training process with the specified hyperparameters. The training
includes validation, checkpointing, and progress monitoring.

Training progress is displayed in real-time, and model checkpoints are saved
automatically. The final trained model can be used for inference and evaluation.

Args:
- cfg_path (str, optional): Path to YAML file defining config overrides.
    If not specified, uses default configuration.
- prefix (str, optional): Prefix to add to checkpoint names.
- seed (int, optional): Integer seed.
- frame_labels (str, optional): Path to frame-label pickle or indexed store for SED training.
- teacher_targets (str, optional): Path to teacher-target pickle or indexed store for distillation.

### tune
**Function**  
```python
tune(cfg_path: Optional[str] = None, param_path: Optional[str] = None, output_path: str = '', annotations_path: str = '', metric: str = 'micro_roc', recordings_path: str = '', train_log_path: str = '', num_trials: int = 0, num_runs: int = 1, extract: bool = False, skip_training: bool = False, classes_path: Optional[str] = None)
```
Find and print the best hyperparameter settings based on exhaustive or random search.

This command performs hyperparameter optimization by training models with different
parameter combinations and evaluating them using the specified metric. It can perform
either exhaustive search (testing all combinations) or random search (testing a
specified number of random combinations). To tune spectrogram settings, the --extract
CLI flag or API parameter specifies that new spectrograms will be extracted before training.
To tune inference settings, the --notrain CLI flag (skip_training API parameter) specifies
that training will be skipped.

The param_path specifies a YAML file that defines the parameters to be tuned, as described in the README.

Args:
- cfg_path (str, optional): Path to YAML file defining config overrides.
- param_path (str, optional): Path to YAML file defining hyperparameters to tune and their search space.
- output_path (str): Required directory where reports will be saved.
- annotations_path (str): Required path to CSV file containing ground truth annotations.
- metric (str): Metric used to compare runs. Options include various MAP and ROC metrics. Default is "micro_roc".
- recordings_path (str, optional): Directory containing audio recordings. Defaults to annotations directory.
- train_log_path (str, optional): Training log directory. Defaults to "logs".
- num_trials (int): Number of random trials to run. If 0 (default), performs exhaustive search.
- num_runs (int): Number of runs to average for each parameter combination. Default is 1.
- extract (bool): Extract new spectrograms before training, to tune spectrogram parameters.
- skip_training (bool): Iterate on inference only, using checkpoints from the last training run.
- classes_path (str, optional): Path to CSV containing class names for extract option. Default is all classes.

### wav2mp3
**Function**  
```python
wav2mp3(dir: str = '', sampling_rate: int = 32000)
```
Convert uncompressed audio files to MP3 format and replace the originals.

This command processes all uncompressed audio files in a directory and converts
them to MP3 format using FFmpeg. Supported input formats include FLAC, WAV, WMA,
AIFF, and other uncompressed audio formats. After successful conversion, the
original files are deleted to save disk space.

The conversion uses a 192k bitrate for good quality while maintaining reasonable
file sizes. This is useful for standardizing audio formats and reducing storage
requirements for large audio datasets.

Args:
- dir (str): Required path to directory containing audio files to convert.
- sampling_rate (int): Output sampling rate in Hz. Default is 32000 Hz.

### xeno
**Function**  
```python
xeno(key: Optional[str] = None, name: str = '', output_dir: str = '', max_downloads: int = 500, ignore_licence: bool = False, scientific_name: bool = False, seen_only: bool = False, workers: int = 4)
```
Download bird song recordings from Xeno-Canto database.

This command uses the Xeno-Canto API v3 to search for and download audio recordings
of bird songs. The API requires authentication via an API key. Recordings are
downloaded as MP3 files and saved to the specified output directory.

To get an API key, register as a Xeno-Canto user and check your account page.
Then specify the key in the --key argument, or set the environment variable XCKEY=<key>.

Args:
- key (str, optional): Xeno-Canto API key for authentication. Can also be set via XCKEY environment variable.
- name (str): Required species name to search for (common name or scientific name).
- output_dir (str): Required directory where downloaded recordings will be saved.
- max_downloads (int): Maximum total recordings, including existing valid XC files. Default is 500; zero or negative means unlimited.
- ignore_licence (bool): If True, ignore license restrictions. By default, excludes BY-NC-ND licensed recordings.
- scientific_name (bool): If True, treat the name as a scientific name rather than common name.
- seen_only (bool): If True, only download recordings where the animal was seen (animal-seen=yes).
- workers (int): Concurrent audio downloads. Default is 4; use 1 for sequential downloads.

### youtube
**Function**  
```python
youtube(id: str = '', output_dir: str = '', sampling_rate: int = 32000) -> None
```
Download an audio recording from Youtube, given a Youtube ID.

Args:
- id (str): Required ID of the clip to download.
- output_dir (str): Required directory where downloaded recordings will be saved.
- sampling_rate (int): Output sampling rate in Hz. Default is 32000.
