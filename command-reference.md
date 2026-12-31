## Command Reference
| Command | Description |
| --- | --- |
| [britekit add-cat](#britekit-add-cat) | Add a category (class group) record to a database. |
| [britekit add-class](#britekit-add-class) | Add a class record to a database. |
| [britekit add-src](#britekit-add-src) | Add a source (e.g. 'Xeno-Canto') record to a database. |
| [britekit add-stype](#britekit-add-stype) | Add a soundtype record to a database. |
| [britekit analyze](#britekit-analyze) | Run inference on audio recordings. |
| [britekit analyze-db](#britekit-analyze-db) | Run inference on a training database. |
| [britekit audioset](#britekit-audioset) | Download recordings from Google Audioset. |
| [britekit calibrate](#britekit-calibrate) | Calibrate an ensemble based on per-segment test results. |
| [britekit ckpt-avg](#britekit-ckpt-avg) | Average the weights of several checkpoints. |
| [britekit ckpt-coreml](#britekit-ckpt-coreml) | Export a checkpoint or directory of checkpoints as Core ML packages. |
| [britekit ckpt-freeze](#britekit-ckpt-freeze) | Freeze the backbone weights of a checkpoint. |
| [britekit ckpt-onnx](#britekit-ckpt-onnx) | Convert a checkpoint to onnx format for use with openvino. |
| [britekit compile-location-catalog](#britekit-compile-location-catalog) | Compile a lightweight administrative-area catalog. |
| [britekit copy-class](#britekit-copy-class) | Copy a class and its records from one database to another. |
| [britekit dedup-rec](#britekit-dedup-rec) | Find and optionally delete duplicate recordings in a database. |
| [britekit dedup-seg](#britekit-dedup-seg) | Find and optionally delete duplicate segments in a database. |
| [britekit del-cat](#britekit-del-cat) | Delete a category (class group) and its classes from a database. |
| [britekit del-class](#britekit-del-class) | Delete a class and associated records from a database. |
| [britekit del-rec](#britekit-del-rec) | Delete a recording and associated records from a database. |
| [britekit del-seg](#britekit-del-seg) | Delete segments that match given images. |
| [britekit del-sgroup](#britekit-del-sgroup) | Delete a spectrogram group from the database. |
| [britekit del-src](#britekit-del-src) | Delete a recording source and associated records from a database. |
| [britekit del-stype](#britekit-del-stype) | Delete a sound type from a database. |
| [britekit embed](#britekit-embed) | Insert spectrogram embeddings into database. |
| [britekit ensemble](#britekit-ensemble) | Find the best ensemble of a given size from a group of checkpoints. |
| [britekit export-training](#britekit-export-training) | Export an indexed training store from the database. |
| [britekit extract-all](#britekit-extract-all) | Insert all spectrograms from recordings into database. |
| [britekit extract-by-csv](#britekit-extract-by-csv) | Insert spectrograms that correspond to rows in a CSV file. |
| [britekit extract-by-image](#britekit-extract-by-image) | Insert spectrograms that correspond to images. |
| [britekit find-lr](#britekit-find-lr) | Suggest a learning rate. |
| [britekit inat](#britekit-inat) | Download recordings from iNaturalist. |
| [britekit init](#britekit-init) | Create default directory structure including sample files. |
| [britekit migrate-occurrence](#britekit-migrate-occurrence) | Migrate an occurrence database to the hierarchical schema. |
| [britekit pickle-frame](#britekit-pickle-frame) | Create a frame-label pickle from analyze-db occlusion sensitivity CSVs. |
| [britekit pickle-frame-infer](#britekit-pickle-frame-infer) | Generate a soft frame-label pickle using an SED ensemble. |
| [britekit pickle-occurrence](#britekit-pickle-occurrence) | Convert an occurrence database to a pickle file for use in inference. |
| [britekit pickle-train](#britekit-pickle-train) | Deprecated alias for export-training. Writes an indexed store directory. |
| [britekit plot-by-csv](#britekit-plot-by-csv) | Plot the recording segments listed in an extract-by-csv file. |
| [britekit plot-db](#britekit-plot-db) | Plot spectrograms from a database. |
| [britekit plot-dir](#britekit-plot-dir) | Plot spectrograms from a directory of recordings. |
| [britekit plot-frame](#britekit-plot-frame) | Inspect a fixed sample of frame labels and compare rounds. |
| [britekit plot-occlude](#britekit-plot-occlude) | Plot analyze-db occlusion frame labels on spectrograms. |
| [britekit plot-rec](#britekit-plot-rec) | Plot spectrograms from a specific recording. |
| [britekit plot-test](#britekit-plot-test) | Plot spectrograms for a class or all classes based on test annotations. |
| [britekit prototype-export](#britekit-prototype-export) | Export class-specific prototypes and their top matching training examples. |
| [britekit reextract](#britekit-reextract) | Re-generate the spectrograms in a database, and add them to the database. |
| [britekit rpt-ann](#britekit-rpt-ann) | Summarize annotations in a per-segment test. |
| [britekit rpt-db](#britekit-rpt-db) | Generate a database summary report. |
| [britekit rpt-epochs](#britekit-rpt-epochs) | Plot the test score for every training epoch. |
| [britekit rpt-iou](#britekit-rpt-iou) | Measure temporal localization quality using IoU. |
| [britekit rpt-labels](#britekit-rpt-labels) | Summarize the output of an inference run. |
| [britekit rpt-test](#britekit-rpt-test) | Generate metrics and reports from test results. |
| [britekit search](#britekit-search) | Search a database for spectrograms similar to one given. |
| [britekit teacher-targets](#britekit-teacher-targets) | Generate soft or hard training targets from a model ensemble. |
| [britekit train](#britekit-train) | Run training. |
| [britekit tune](#britekit-tune) | Tune hyperparameters using exhaustive or random search. |
| [britekit wav2mp3](#britekit-wav2mp3) | Convert uncompressed audio or flac to mp3. |
| [britekit xeno](#britekit-xeno) | Download recordings from Xeno-Canto. |
| [britekit youtube](#britekit-youtube) | Download a recording from Youtube. |

### britekit add-cat
```
Usage: britekit add-cat [OPTIONS]

  Add a category (class group) record to the training database.

  Categories are used to group related classes together in the database. For
  example, you might have categories like "Birds", "Mammals", or "Insects" that
  contain multiple related species classes.

Options:
  -d, --db TEXT  Path to the database.
  --name TEXT    Category name  [required]
  --help         Show this message and exit.
```
### britekit add-class
```
Usage: britekit add-class [OPTIONS]

  Add a class record to the training database.

  Classes represent the target species or sound categories for training and
  inference. Each class must belong to a category and can have both primary and
  alternate names/codes. This is typically used to add new species or sound
  types to the training database.

Options:
  -d, --db TEXT    Path to the database.
  --cat TEXT       Category name
  --name TEXT      Class name  [required]
  --code TEXT      Class code  [required]
  --alt_name TEXT  Class alternate name
  --alt_code TEXT  Class alternate code
  --help           Show this message and exit.
```
### britekit add-src
```
Usage: britekit add-src [OPTIONS]

  Add a source record to the training database.

  Sources track where audio recordings originated from, such as "Xeno-Canto",
  "Macaulay Library", "iNaturalist", or custom field recordings. This helps
  maintain provenance and can be useful for data quality analysis.

Options:
  -d, --db TEXT  Path to the database.
  --name TEXT    Source name  [required]
  --help         Show this message and exit.
```
### britekit add-stype
```
Usage: britekit add-stype [OPTIONS]

  Add a sound type record to the training database.

  Sound types describe the nature of the audio content, such as "Song", "Call",
  "Alarm", "Drumming", etc. This helps categorize different types of
  vocalizations or sounds produced by the same species.

Options:
  -d, --db TEXT  Path to the database.
  --name TEXT    Soundtype name  [required]
  --help         Show this message and exit.
```
### britekit analyze
```
Usage: britekit analyze [OPTIONS] [INPUT_PATH]

  Run inference on audio recordings to detect and classify sounds.

  This command processes audio files or directories and generates predictions
  using a trained model or ensemble. The output can be saved as Audacity labels,
  CSV files, or both.

Options:
  -c, --cfg PATH          Path to YAML file defining config overrides.
  -i, --input PATH        Path to input directory or recording (alternative to
                          positional INPUT_PATH).
  -o, --output DIRECTORY  Path to output directory (optional, defaults to input
                          directory).
  -r, --rtype TEXT        Output format type. Options are "audacity", "csv", or
                          "both". Default="audacity".
  --start TEXT            Where to start processing each recording, in seconds.
                          For example, '71' and '1:11' have the same meaning,
                          and cause the first 71 seconds to be ignored. Default
                          = 0.
  -m, --min_score FLOAT   Threshold, so predictions lower than this value are
                          excluded.
  --threads INTEGER       Number of threads (optional, default = 3)
  --overlap FLOAT         Amount of segment overlap in seconds.
  --seg FLOAT             Optional segment length in seconds. If specified,
                          labels are fixed-length. Otherwise they are variable-
                          length.
  --top                   If specified, show the top scores for the first
                          spectrogram, then stop.
  --ckpt PATH             Path to checkpoint file or directory, overriding
                          ckpt_folder in config.
  --debug                 If specified, turn on debug logging.
  --help                  Show this message and exit.
```
### britekit analyze-db
```
Usage: britekit analyze-db [OPTIONS]

  Run inference on segments in a training database.

  Running inference on a training database can be used to identify bad or
  difficult training segments, or to identify classes that are likely to be
  mistaken for each other.

Options:
  -c, --cfg PATH          Path to YAML file defining config overrides.
  -d, --db TEXT           Path to the training database.
  --name TEXT             Class name. Default is all classes.
  --classes FILE          Path to CSV containing class names. Default is all
                          classes.
  --sgroup TEXT           Spectrogram group name. Defaults to 'default'.
  -o, --output DIRECTORY  Path to output directory.  [required]
  --plot                  If specified, plot spectrograms per class by ascending
                          score.
  --max FLOAT             Save details and plot only if score less than this
                          (default = 0.95).
  --occlude               If specified, run occlusion sensitivity analysis and
                          save per-class CSVs.
  --help                  Show this message and exit.
```
### britekit audioset
```
Usage: britekit audioset [OPTIONS]

  Download audio recordings from Google AudioSet.

  This command downloads audio clips from Google AudioSet, a large-scale dataset
  of audio events. You can either download a curated set of recordings or search
  for a specific audio class. When using --rpt flag with a class name, it
  generates a report on associated secondary classes instead of downloading
  recordings.

  Most AudioSet clips contain multiple classes (e.g., "train", "wind",
  "speech"). The report shows which other classes commonly co-occur with the
  specified class.

Options:
  --name TEXT             Class name.
  --curated FILE          Path to CSV with curated list of clips.
  -o, --output DIRECTORY  Output directory.  [required]
  --max INTEGER           Maximum number of recordings to download. Default =
                          500.
  --sr INTEGER            Output sampling rate (default = 32000).
  --skip INTEGER          Skip this many initial recordings (default = 0).
  --rpt                   Report on secondary classes associated with the
                          specified class.
  --root DIRECTORY        Root directory containing data directory.
  --help                  Show this message and exit.
```
### britekit calibrate
```
Usage: britekit calibrate [OPTIONS]

  Calibrate model predictions using per-segment test results.

  This command generates calibration plots and analysis to assess how well model
  prediction scores align with actual probabilities. It compares predicted
  scores against ground truth annotations to determine if the model is
  overconfident or underconfident in its predictions.

  The calibration process helps improve model reliability by adjusting
  prediction scores to better reflect true probabilities.

Options:
  -a, --annotations FILE      Path to CSV file containing annotations or ground
                              truth).  [required]
  -l, --labels TEXT           Directory containing Audacity labels. If a
                              subdirectory of recordings directory, only the
                              subdirectory name is needed.  [required]
  -o, --output DIRECTORY      Path to output directory.  [required]
  -r, --recordings DIRECTORY  Recordings directory. Default is directory
                              containing annotations file.
  --cutoff FLOAT              When calibrating, ignore predictions below this
                              (default = .4)
  --coef FLOAT                Use this coefficient in the calibration plot.
  --inter FLOAT               Use this intercept in the calibration plot.
  --help                      Show this message and exit.
```
### britekit ckpt-avg
```
Usage: britekit ckpt-avg [OPTIONS]

  Average the weights of multiple model checkpoints to create an ensemble
  checkpoint.

  This command loads multiple checkpoint files from a directory and creates a
  new checkpoint with averaged weights.

Options:
  -i, --input DIRECTORY  Directory containing checkpoints to average  [required]
  -o, --output FILE      Optional path to output checkpoint. Default is
                         average.ckpt in the input directory
  --help                 Show this message and exit.
```
### britekit ckpt-coreml
```
Usage: britekit ckpt-coreml [OPTIONS]

  Export a checkpoint or directory of checkpoints as Core ML packages.

  Writes companion .mlpackage directories alongside the original checkpoints.
  The batch limit defaults to infer.coreml_block_size. Duration defaults to the
  checkpoint setting and must match the inference window.

Options:
  -i, --input PATH            Checkpoint file or directory.  [required]
  -c, --cfg FILE              YAML configuration.
  --batch-size INTEGER RANGE  Maximum clips per batch.  [x>=1]
  --precision [fp16|fp32]     [default: fp16]
  --duration FLOAT RANGE      Inference window in seconds.  [x>0]
  --help                      Show this message and exit.
```
### britekit ckpt-freeze
```
Usage: britekit ckpt-freeze [OPTIONS]

  Freeze the backbone weights of a checkpoint to reduce file size and improve
  inference speed.

  This command loads a PyTorch checkpoint and freezes the backbone weights,
  which removes training-specific information like gradients and optimizer
  states. This significantly reduces the checkpoint file size and can improve
  inference performance.

  The original checkpoint is preserved with a ".original" extension, and the
  frozen version replaces the original file. Frozen checkpoints are optimized
  for deployment and inference rather than continued training.

Options:
  -i, --input PATH  Path to checkpoint file or directory of checkpoints to
                    freeze  [required]
  --help            Show this message and exit.
```
### britekit ckpt-onnx
```
Usage: britekit ckpt-onnx [OPTIONS]

  Convert a PyTorch checkpoint to ONNX format for deployment with OpenVINO.

  This command converts a trained PyTorch model checkpoint to ONNX (Open Neural
  Network Exchange) format, which enables deployment using Intel's OpenVINO
  toolkit. ONNX format allows for optimized inference on CPU.

  The conversion process creates a new ONNX file with the same base name as the
  input checkpoint.

Options:
  -c, --cfg PATH    Path to YAML file defining config overrides.
  -i, --input PATH  Path to checkpoint file or directory of checkpoints to
                    convert to ONNX format  [required]
  --help            Show this message and exit.
```
### britekit compile-location-catalog
```
Usage: britekit compile-location-catalog [OPTIONS]

Options:
  --input FILE   Schema-v2 occurrence database.  [required]
  --output FILE  Location catalog database to create.  [required]
  --help         Show this message and exit.
```
### britekit copy-class
```
Usage: britekit copy-class [OPTIONS]

  Copy a class and all its associated records from one training database to
  another.

  Copies the class record along with its category, all associated recordings
  (and their sources), segments, spectrograms, and SegmentClass links. Records
  that already exist in the destination database (matched by name or
  filename+source) are reused rather than duplicated. The class must not already
  exist in the destination database.

  When a limit is set, only the selected segments and their associated
  recordings are copied.

Options:
  --src-db FILE        Path to the source training database.  [required]
  --dest-db FILE       Path to the destination training database.  [required]
  --name TEXT          Name of the class to copy.  [required]
  --max INTEGER RANGE  Randomly select up to this many segments to copy.  [x>=0]
  --help               Show this message and exit.
```
### britekit dedup-rec
```
Usage: britekit dedup-rec [OPTIONS]

  Find and optionally delete duplicate recordings in the training database.

  This command scans the database for recordings of the same class that appear
  to be duplicates. It uses a two-stage detection approach: 1. Compare recording
  durations (within 0.1 seconds tolerance) 2. Compare spectrogram embeddings of
  the first few spectrograms (within the specified cosine distance)

  Duplicates are identified by comparing the first 3 spectrogram embeddings from
  each recording using cosine distance.

Options:
  -c, --cfg PATH  Path to YAML file defining config overrides.
  -d, --db FILE   Path to the database. Defaults to value of
                  cfg.train.training_db.
  --name TEXT     Class name  [required]
  --del           If specified, remove duplicate recordings from the database.
  --sgroup TEXT   Spectrogram group name. Defaults to 'default'.
  --dist FLOAT    Maximum cosine distance for matching embeddings. Default =
                  0.02.
  --help          Show this message and exit.
```
### britekit dedup-seg
```
Usage: britekit dedup-seg [OPTIONS]

  Find and optionally delete duplicate segments in the training database.

  This command scans the database for segments of the same class that are very
  similar.

Options:
  -c, --cfg PATH          Path to YAML file defining config overrides.
  -d, --db FILE           Path to the database. Defaults to value of
                          cfg.train.training_db.
  -o, --output DIRECTORY  Path to output directory.  [required]
  --name TEXT             Class name  [required]
  --del                   If specified, remove duplicate segments from the
                          database.
  --sgroup TEXT           Spectrogram group name. Defaults to 'default'.
  --threshold FLOAT       Treat as duplicates if cosine similarity >= threshold.
                          Default = 0.99.
  --noplot                If specified, do not plot spectrograms.
  --help                  Show this message and exit.
```
### britekit del-cat
```
Usage: britekit del-cat [OPTIONS]

  Delete a category and all its associated data from the training database.

  This command performs a cascading delete that removes the category, all its
  classes, all recordings belonging to those classes, and all spectrograms from
  those recordings. This is a destructive operation that cannot be undone.

Options:
  -d, --db TEXT  Path to the training database.
  --name TEXT    Category name.  [required]
  --help         Show this message and exit.
```
### britekit del-class
```
Usage: britekit del-class [OPTIONS]

  Delete a class and all its associated data from the training database.

  This command removes the class, all recordings belonging to that class, and
  all spectrograms from those recordings. This is a destructive operation that
  cannot be undone and will affect any training data associated with this class.

Options:
  -d, --db TEXT  Path to the training database.
  --name TEXT    Class name.  [required]
  --help         Show this message and exit.
```
### britekit del-rec
```
Usage: britekit del-rec [OPTIONS]

  Delete a recording and all its spectrograms from the training database.

  This command removes a specific audio recording and all spectrograms that were
  extracted from it.

Options:
  -d, --db TEXT  Path to the training database.
  --name TEXT    Recording file name.  [required]
  --help         Show this message and exit.
```
### britekit del-seg
```
Usage: britekit del-seg [OPTIONS]

  Delete segments that correspond to images in a given directory.

  This command parses image filenames to identify and delete corresponding
  segments from the database. Images are typically generated by the plot-db or
  search commands, and their filenames contain the recording name and time
  offset.

  This is useful for removal of segments based on visual inspection of plots,
  allowing you to remove low-quality or incorrectly labeled segments. Exactly
  one of the csv_path and dir_path arguments must be specified.

Options:
  -d, --db TEXT  Path to the training database.
  --name TEXT    Class name.  [required]
  --csv FILE     Path to CSV file containing two columns (recording and offset)
                 to identify segments to delete. Exactly one of --csv and --dir
                 must be specified.
  --dir TEXT     Path to directory containing images. Exactly one of --csv and
                 --dir must be specified.
  --help         Show this message and exit.
```
### britekit del-sgroup
```
Usage: britekit del-sgroup [OPTIONS]

  Delete a spectrogram group and all its spectrogram values from the training
  database.

  Spectrogram groups organize spectrograms by processing parameters or
  extraction method. This command removes the entire group and all spectrograms
  within it.

Options:
  -d, --db TEXT  Path to the training database.
  --name TEXT    Spec group name.  [required]
  --help         Show this message and exit.
```
### britekit del-src
```
Usage: britekit del-src [OPTIONS]

  Delete a recording source and all its associated data from the training
  database.

  This command performs a cascading delete that removes the source, all
  recordings from that source, and all spectrograms from those recordings. This
  is useful for removing entire datasets from a specific source (e.g., removing
  all Xeno-Canto data).

Options:
  -d, --db TEXT  Path to the training database.
  --name TEXT    Source name.  [required]
  --help         Show this message and exit.
```
### britekit del-stype
```
Usage: britekit del-stype [OPTIONS]

  Delete a sound type from the training database.

  This command removes a sound type definition but preserves the spectrograms
  that were labeled with this sound type. The spectrograms will have their
  soundtype_id field set to null, effectively removing the sound type
  classification while keeping the audio data.

Options:
  -d, --db TEXT  Path to the training database.
  --name TEXT    Sound type name.  [required]
  --help         Show this message and exit.
```
### britekit embed
```
Usage: britekit embed [OPTIONS]

  Generate embeddings for spectrograms and insert them into the database.

  This command uses a trained model to generate embeddings (feature vectors) for
  spectrograms in the training database. These embeddings can be used for
  similarity search and other downstream tasks. The embeddings are compressed
  and stored in the database.

Options:
  -c, --cfg PATH  Path to YAML file defining config overrides.
  -d, --db TEXT   Path to the database.
  --name TEXT     Class name
  --sgroup TEXT   Spectrogram group name. Defaults to 'default'.
  --help          Show this message and exit.
```
### britekit ensemble
```
Usage: britekit ensemble [OPTIONS]

  Find the best ensemble of a given size from a group of checkpoints.

  Given a directory containing checkpoints, and an ensemble size (default=3),
  select random ensembles of the given size and test each one to identify the
  best ensemble.

Options:
  -c, --cfg PATH                  Path to YAML file defining config overrides.
  --ckpt DIRECTORY                Directory containing checkpoints.  [required]
  -e, --ensemble_size INTEGER     Number of checkpoints in ensemble (default=3).
  -n, --num_tries INTEGER         Maximum number of ensembles to try
                                  (default=100).
  -m, --metric [macro_pr|micro_pr|macro_roc|micro_roc]
                                  Metric used to compare ensembles
                                  (default=micro_roc). Macro-averaging uses
                                  annotated classes only, but micro-averaging
                                  uses all classes.
  -a, --annotations FILE          Path to CSV file containing annotations or
                                  ground truth).  [required]
  -r, --recordings DIRECTORY      Recordings directory. Default is directory
                                  containing annotations file.
  --save DIRECTORY                Directory to copy ensemble into.
  --greedy                        If specified, use a greedy algorithm, which
                                  runs faster.
  --help                          Show this message and exit.
```
### britekit export-training
```
Usage: britekit export-training [OPTIONS]

  Export database spectrograms to an indexed training store.

  Writes original compressed spectrograms incrementally into a new directory,
  with memory-mappable indexes and labels. Only selection metadata is held in
  RAM. The directory must not exist; incomplete exports are not published. Use
  its path as train.training_data when training.

Options:
  -c, --cfg PATH           Path to YAML file defining config overrides.
  --classes TEXT           Path to CSV containing class names to export
                           (optional). Default is all classes.
  -d, --db TEXT            Path to the training database.
  -o, --output TEXT        Output directory. Default is "data/training".
  --root DIRECTORY         Root directory containing data directory.
  -m, --max INTEGER RANGE  Maximum spectrograms assigned to each primary class.
                           [x>=1]
  --sgroup TEXT            Spectrogram group name. Defaults to 'default'.
  --help                   Show this message and exit.
```
### britekit extract-all
```
Usage: britekit extract-all [OPTIONS]

  Extract all spectrograms from audio recordings and insert them into the
  training database.

  This command processes all audio files in a directory and extracts
  spectrograms using sliding windows with optional overlap. The spectrograms are
  then inserted into the training database for use in model training. If the
  specified class doesn't exist, it will be automatically created.

Options:
  -c, --cfg PATH      Path to YAML file defining config overrides.
  -d, --db TEXT       Path to the training database.
  --cat TEXT          Category name, e.g. 'bird' for when new class is added.
                      Defaults to 'default'.
  --code TEXT         Class code for when new class is added.
  --name TEXT         Class name.  [required]
  --dir DIRECTORY     Path to directory containing recordings.  [required]
  --max-spec INTEGER  Maximum spectrograms per recording; sampled evenly by
                      default or randomly with --random.
  --max-rec INTEGER   Maximum number of recordings to process.
  --overlap FLOAT     Spectrogram overlap in seconds. Defaults to value in the
                      config file.
  --src TEXT          Source name for inserted recordings. Defaults to
                      'default'.
  --sgroup TEXT       Spectrogram group name. Defaults to 'default'.
  --include-existing  Also extract new offsets from recordings already in the
                      database.
  --random            Randomize recording selection and spectrogram offsets.
  --help              Show this message and exit.
```
### britekit extract-by-csv
```
Usage: britekit extract-by-csv [OPTIONS]

  Extract spectrograms that correspond to rows in a CSV file.

  This command parses a CSV file to identify the corresponding audio segments
  and extracts those spectrograms from the original recordings. This is useful
  when you have pre-selected spectrograms (e.g., from manual review or search
  results) and want to extract only those specific segments. The CSV file needs
  two columns: recording and offset, where recording is the stem of the
  recording file name (e.g. XC12345) and offset is the offset in seconds from
  the start of the recording.

Options:
  -c, --cfg PATH        Path to YAML file defining config overrides.
  -d, --db TEXT         Path to the training database.
  --cat TEXT            Category name, e.g. 'bird' for when new class is added.
                        Defaults to 'default'.
  --code TEXT           Class code for when new class is added.
  --name TEXT           Class name.  [required]
  --rec-dir DIRECTORY   Path to directory containing recordings.  [required]
  --csv FILE            Path to CSV file containing two columns (recording and
                        offset) to identify segments to extract.  [required]
  --dest-dir DIRECTORY  Copy used recordings to this directory if specified.
  --src TEXT            Source name for inserted recordings. Defaults to
                        'default'.
  --sgroup TEXT         Spectrogram group name. Defaults to 'default'.
  --help                Show this message and exit.
```
### britekit extract-by-image
```
Usage: britekit extract-by-image [OPTIONS]

  Extract spectrograms that correspond to existing spectrogram images.

  This command parses spectrogram image filenames to identify the corresponding
  audio segments and extracts those specific spectrograms from the original
  recordings. This is useful when you have pre-selected spectrograms (e.g., from
  manual review or search results) and want to extract only those specific
  segments.

  The images contain metadata in their filenames (recording name and time
  offset) that allows the command to locate and extract the corresponding audio
  segments.

Options:
  -c, --cfg PATH        Path to YAML file defining config overrides.
  -d, --db TEXT         Path to the training database.
  --cat TEXT            Category name, e.g. 'bird' for when new class is added.
                        Defaults to 'default'.
  --code TEXT           Class code for when new class is added.
  --name TEXT           Class name.  [required]
  --rec-dir DIRECTORY   Path to directory containing recordings.  [required]
  --spec-dir DIRECTORY  Path to directory containing spectrogram images.
                        [required]
  --dest-dir DIRECTORY  Copy used recordings to this directory if specified.
  --src TEXT            Source name for inserted recordings. Defaults to
                        'default'.
  --sgroup TEXT         Spectrogram group name. Defaults to 'default'.
  --help                Show this message and exit.
```
### britekit find-lr
```
Usage: britekit find-lr [OPTIONS]

  Find an optimal learning rate for model training using the learning rate
  finder.

  This command runs a learning rate finder that tests a range of learning rates
  on a small number of training batches to determine the optimal learning rate.
  It generates a plot showing loss vs. learning rate and suggests the best rate
  based on the steepest negative gradient in the loss curve.

  The suggested learning rate helps ensure stable and efficient training by
  avoiding rates that are too high (causing instability) or too low (slow
  convergence).

Options:
  -c, --cfg PATH             Path to YAML file defining config overrides.
  -n, --num-batches INTEGER  Number of batches to analyze
  --help                     Show this message and exit.
```
### britekit inat
```
Usage: britekit inat [OPTIONS]

  Download audio recordings from iNaturalist observations.

  This command searches iNaturalist for observations of a specified species that
  contain audio recordings. It downloads the audio files and creates a CSV file
  mapping the downloaded files to their iNaturalist observation URLs for
  reference.

  Observations with "needs_id" quality are excluded unless explicitly requested.
  The command respects the maximum download limit and can optionally add
  filename prefixes.

Options:
  --name TEXT              Species name.  [required]
  -o, --output DIRECTORY   Output directory.  [required]
  --max INTEGER            Maximum total matching recordings, including existing
                           valid files. Default = 500; <=0 is unlimited.
  --workers INTEGER RANGE  Concurrent audio downloads.  [default: 4; x>=1]
  --noprefix               By default, filenames use an 'N' prefix and recording
                           number. Specify this flag to skip the prefix.
  --nover                  If specified, include recordings that have not been
                           verified. By default they are excluded.
  --help                   Show this message and exit.
```
### britekit init
```
Usage: britekit init [OPTIONS]

  Setup default BriteKit directory structure and copy packaged sample files.

  This command copies files from the built-in `britekit.install` package (kept
  alongside the library code) into a folder you specify, and creates a default
  directory structure.

Options:
  --dest DIRECTORY  Root directory to copy under (default is working directory).
  --help            Show this message and exit.
```
### britekit migrate-occurrence
```
Usage: britekit migrate-occurrence [OPTIONS]

Options:
  --input FILE     Schema-v1 occurrence database.  [required]
  --output FILE    Schema-v2 occurrence database to create.  [required]
  --metadata FILE  JSON file defining region-pack and administrative-area
                   metadata.  [required]
  --help           Show this message and exit.
```
### britekit pickle-frame
```
Usage: britekit pickle-frame [OPTIONS]

  Create a frame-label pickle from analyze-db occlusion sensitivity CSVs.

  For each segment, uses occlusion-sensitivity scores produced by the analyze-db
  --occlude flag to determine which spectrogram frames contain the target class.
  The number of frames is derived from cfg.audio.spec_duration *
  cfg.train.sed_fps.

Options:
  -c, --cfg PATH         Path to YAML file defining config overrides.
  -i, --input DIRECTORY  Directory containing per-class CSV files from analyze-
                         db --occlude.  [required]
  -o, --output TEXT      Output pickle file path.  [required]
  --alpha FLOAT          Score drop threshold as a fraction of the original
                         score (default 0.05). Lower values are more
                         conservative (wider active regions).
  --csv DIRECTORY        Optional directory for per-class output CSVs with
                         segment IDs and frame labels.
  --names FILE           Optional path to a text file listing CSV filenames (one
                         per line) to process. Default is all CSV files in the
                         input directory.
  --pad INTEGER          Number of extra frame labels to add on each side of the
                         active region (default 0). Clamped to segment
                         boundaries.
  --help                 Show this message and exit.
```
### britekit pickle-frame-infer
```
Usage: britekit pickle-frame-infer [OPTIONS] TRAIN_PICKLE_PATH

  Generate soft frame labels using a checkpoint or ensemble.

  Read the spectrograms, segment IDs and class labels from a training pickle.
  For each segment, average the checkpoints' uncalibrated frame probabilities
  for its labeled class. Save the same dictionary as pickle-frame: {segment_id:
  float32 array of shape (num_frames,)}. No thresholding, padding, normalization
  by peak score, or filling of gaps is applied, except for the full-segment
  override below.

  For segments labeled with a class in full_segment_classes, replace the entire
  curve with ones. Names must exactly match class_names in the training pickle;
  unknown names are errors. This can be used for classes such as Noise, Insects
  and Other when their temporal localization is not needed. Other segments
  retain their inferred probabilities. No classes are overridden by default.

  Every segment must have exactly one class label. Checkpoints must provide SED
  frame outputs, cover the training classes, and share the source frontend,
  segment duration and sed_fps. Class order may differ; classes are matched by
  code. Each checkpoint supplies its own linear-to-dB preprocessing settings.
  The training pickle must contain features from the same frontend used to train
  the checkpoints; it does not contain metadata to verify this fully.

  Set train.frame_labels to the output file for subsequent training, with
  audio.spec_duration and train.sed_fps matching the checkpoints. Existing
  segment labels are retained. This does not require teacher_targets. The
  inference device is selected automatically, as for analyze.

Options:
  --checkpoints PATH           SED checkpoint or directory containing an
                               ensemble.  [required]
  -o, --output FILE            Output frame-label pickle for train.frame_labels.
                               [required]
  -c, --cfg FILE               YAML overrides; checkpoint audio settings take
                               precedence.
  --batch-size INTEGER RANGE   [default: 256; x>=1]
  --full-segment-classes FILE  Path to a text file of class names whose labeled
                               segments receive all-one frame labels (one entry
                               per row, no header). Names must exactly match the
                               training pickle.
  --help                       Show this message and exit.
```
### britekit pickle-occurrence
```
Usage: britekit pickle-occurrence [OPTIONS]

  Convert an occurrence database to a pickle file for use in inference.

Options:
  -c, --cfg PATH     Path to YAML file defining config overrides.
  -d, --db TEXT      Path to the occurrence database. Defaults to
                     'data/occurrence.db'
  -o, --output TEXT  Output file path. Default is "data/occurrence.pkl".
  --help             Show this message and exit.
```
### britekit pickle-train
```
Usage: britekit pickle-train [OPTIONS]

  Deprecated alias for export-training. Writes an indexed store directory.
  (DEPRECATED: Use export-training; output is an indexed store directory.)

Options:
  -c, --cfg PATH           Path to YAML file defining config overrides.
  --classes TEXT           Path to CSV containing class names to export
                           (optional). Default is all classes.
  -d, --db TEXT            Path to the training database.
  -o, --output TEXT        Output directory. Default is "data/training".
  --root DIRECTORY         Root directory containing data directory.
  -m, --max INTEGER RANGE  Maximum spectrograms assigned to each primary class.
                           [x>=1]
  --sgroup TEXT            Spectrogram group name. Defaults to 'default'.
  --help                   Show this message and exit.
```
### britekit plot-by-csv
```
Usage: britekit plot-by-csv [OPTIONS]

  Plot the recording segments listed in an extract-by-csv file.

  Each row supplies a recording filename or stem and a start offset in seconds.
  Write one JPEG per distinct recording and offset using the configured segment
  duration and spectrogram settings. Use full filenames for ambiguous stems.

Options:
  -i, --input, --rec-dir DIRECTORY
                                  Directory containing the recordings.
                                  [required]
  --csv FILE                      CSV with recording and offset columns.
                                  [required]
  -o, --output DIRECTORY          Directory for spectrogram JPEGs.  [required]
  -c, --cfg FILE                  YAML configuration overrides.
  --ndims                         Hide the time and frequency axes.
  --power FLOAT                   Raise the displayed spectrogram to this power.
  --help                          Show this message and exit.
```
### britekit plot-db
```
Usage: britekit plot-db [OPTIONS]

  Plot spectrograms from a training database for a specific class.

  This command extracts spectrograms from the training database for a given
  class and saves them as JPEG images. It can filter recordings by filename
  prefix and limit the number of spectrograms plotted.

Options:
  -c, --cfg PATH          Path to YAML file defining config overrides.
  --name TEXT             Plot spectrograms for this class.  [required]
  -d, --db TEXT           Path to the training database.
  --ndims                 If specified, do not show seconds on x-axis and
                          frequencies on y-axis.
  --max INTEGER           Max number of spectrograms to plot.
  -o, --output DIRECTORY  Path to output directory.  [required]
  --prefix TEXT           Only include recordings that start with this prefix.
  --power FLOAT           Raise spectrograms to this power. Lower values show
                          more detail.
  --sgroup TEXT           Spectrogram group name. Defaults to 'default'.
  --augment               If specified, apply the configured augmentation
                          pipeline before plotting.
  --vmin FLOAT            Fixed lower color limit.
  --vmax FLOAT            Fixed upper color limit.
  --type TEXT             Only plot segments with this sound type for the
                          selected class (e.g., song, call, unknown).
  --help                  Show this message and exit.
```
### britekit plot-dir
```
Usage: britekit plot-dir [OPTIONS]

  Plot spectrograms for all audio recordings in a directory.

  This command processes all audio files in a directory and generates
  spectrogram images. It can either plot each recording as a single spectrogram
  or break recordings into overlapping segments.

Options:
  -c, --cfg PATH          Path to YAML file defining config overrides.
  --ndims                 If specified, do not show seconds on x-axis and
                          frequencies on y-axis.
  -i, --input DIRECTORY   Path to input directory.  [required]
  -o, --output DIRECTORY  Path to output directory.  [required]
  --all                   If specified, plot whole recordings in one spectrogram
                          each. Otherwise break them up into segments.
  --overlap FLOAT         Spectrogram overlap in seconds. Default = 0.
  --power FLOAT           Raise spectrograms to this power. Lower values show
                          more detail.
  --csv FILE              Path to CSV file with 'recording' and 'offset'
                          columns. If specified, only plot those segments.
  --help                  Show this message and exit.
```
### britekit plot-frame
```
Usage: britekit plot-frame [OPTIONS] FRAME_PICKLE_PATH

  Save a fixed sample of spectrograms and soft frame labels for inspection.

  On the first run, supply --train-pickle and --cfg describing its audio
  settings and sed_fps. Sample up to per_class examples per class without using
  confidence scores, preferring different recordings. Save a self-contained
  review directory: selection.json (IDs/settings), sample.pkl (selected training
  spectrograms), labels.pkl (selected frame labels in pickle-frame format), and
  an HTML gallery.

  For the next round, supply --baseline with that directory and the new frame
  pickle. Reuse the exact sample and saved display settings, overlaying old and
  new labels. No training pickle or config is needed. Missing IDs or different
  frame lengths are errors; examples are never silently replaced or resampled.
  Output directories must be new to preserve earlier inspection results.

Options:
  --train-pickle FILE        Training pickle for the first round.
  --baseline DIRECTORY       Previous plot-frame output directory; reuse its
                             sample and settings.
  -c, --cfg FILE             Initial spectrogram and frame-grid settings.
  -o, --output DIRECTORY     New output directory.  [required]
  --per-class INTEGER RANGE  [default: 5; x>=1]
  --seed INTEGER             [default: 42]
  --help                     Show this message and exit.
```
### britekit plot-occlude
```
Usage: britekit plot-occlude [OPTIONS]

  Plot spectrograms with occlusion-derived frame labels.

  Given a CSV generated by analyze-db --occlude, this command computes the same
  frame labels as pickle-frame and saves one spectrogram image per CSV row.
  Frames labelled 1 are highlighted in orange; frames labelled 0 are shaded
  blue.

Options:
  -c, --cfg PATH          Path to YAML file defining config overrides.
  -i, --input FILE        CSV file generated by analyze-db --occlude.
                          [required]
  -o, --output DIRECTORY  Directory where spectrogram images will be saved.
                          [required]
  -d, --db TEXT           Path to the training database.
  --alpha FLOAT           Score drop threshold as a fraction of the original
                          score (default 0.05). Lower values are more
                          conservative (wider active regions).
  --pad INTEGER           Number of extra frame labels to add on each side of
                          the active region (default 0). Clamped to segment
                          boundaries.
  --sgroup TEXT           Spectrogram group name. Defaults to 'default'.
  --rec TEXT              Recording filename to plot. If specified, only
                          segments from this recording are processed.
  --help                  Show this message and exit.
```
### britekit plot-rec
```
Usage: britekit plot-rec [OPTIONS]

  Plot spectrograms for a specific audio recording.

  This command processes a single audio file and generates spectrogram images.
  It can either plot the entire recording as one spectrogram or break it into
  overlapping segments.

Options:
  -c, --cfg PATH          Path to YAML file defining config overrides.
  --ndims                 If specified, do not show seconds on x-axis and
                          frequencies on y-axis.
  -i, --input FILE        Path to input file.  [required]
  -o, --output DIRECTORY  Path to output directory.  [required]
  --all                   If specified, plot whole recordings in one spectrogram
                          each. Otherwise break them up into segments.
  --overlap FLOAT         Spectrogram overlap in seconds. Default = 0.
  --power FLOAT           Raise spectrograms to this power. Lower values show
                          more detail.
  --help                  Show this message and exit.
```
### britekit plot-test
```
Usage: britekit plot-test [OPTIONS]

  Plot spectrograms for a class or all classes based on test annotations.

  Given a test annotations CSV file, for each selected class, plot a spectrogram
  at each segment where the class is present. Optionally restrict to a given
  class. If all classes, create an output directory per class.

Options:
  -c, --cfg PATH          Path to YAML file defining config overrides.
  --ndims                 If specified, do not show seconds on x-axis and
                          frequencies on y-axis.
  -a, --annotations FILE  Path to CSV file containing annotations or ground
                          truth).  [required]
  -o, --output DIRECTORY  Path to output directory.  [required]
  --name TEXT             Class name. Default is all classes.
  --power FLOAT           Raise spectrograms to this power. Lower values show
                          more detail.
  --help                  Show this message and exit.
```
### britekit prototype-export
```
Usage: britekit prototype-export [OPTIONS]

  Export class-specific prototypes and their top matching training examples.

Options:
  --train-pickle FILE         [required]
  --checkpoint FILE           [required]
  --output PATH               [required]
  --top-k INTEGER RANGE       [default: 5; x>=1]
  --batch-size INTEGER RANGE  [default: 16; x>=1]
  --device TEXT
  --help                      Show this message and exit.
```
### britekit reextract
```
Usage: britekit reextract [OPTIONS]

  Re-generate spectrograms from audio recordings and update the training
  database.

  This command extracts spectrograms from audio recordings and imports them into
  the training database. It can process all classes in the database or specific
  classes specified by name or CSV file. If the specified spectrogram group
  already exists, it will be deleted and recreated.

  In check mode, it only verifies that all required audio files are accessible
  without updating the database.

Options:
  -c, --cfg PATH  Path to YAML file defining config overrides.
  -d, --db FILE   Path to the database. Defaults to value of
                  cfg.train.training_db.
  --name TEXT     Optional class name. If this and --classes are omitted, do all
                  classes.
  --classes FILE  Path to CSV listing classes to reextract. Alternative to
                  --name. If this and --name are omitted, do all classes.
  --offset FLOAT  Add to spectrogram offsets. Used when changing the spectrogram
                  duration. Default is 0.
  --check         If specified, just check if all specified recordings are
                  accessible and do not update the database.
  --sgroup TEXT   Spectrogram group name. Defaults to 'default'.
  --help          Show this message and exit.
```
### britekit rpt-ann
```
Usage: britekit rpt-ann [OPTIONS]

  Summarize per-segment annotations from a test dataset.

  This command reads annotation data from a CSV file and generates summary
  reports showing the total duration and number of distinct recordings for each
  class, along with per-recording duration breakdowns.

Options:
  -a, --annotations FILE  Path to CSV file containing annotations or ground
                          truth).  [required]
  -o, --output DIRECTORY  Path to output directory.  [required]
  --help                  Show this message and exit.
```
### britekit rpt-db
```
Usage: britekit rpt-db [OPTIONS]

  Generate a comprehensive summary report of the training database.

  This command analyzes the training database and generates detailed reports
  about class distributions, spectrogram groups, and data organization. The
  reports help understand the composition and quality of training data and can
  be used for data management and quality control.

Options:
  -c, --cfg PATH          Path to YAML file defining config overrides.
  -d, --db TEXT           Path to the training database.
  -o, --output DIRECTORY  Path to output directory.  [required]
  --help                  Show this message and exit.
```
### britekit rpt-epochs
```
Usage: britekit rpt-epochs [OPTIONS]

  Given a checkpoint directory and a test, run every checkpoint against the test
  and measure the micro-averaged PR-AUC and ROC-AUC scores, and then plot them.
  This is useful to determine the number of training epochs needed.

Options:
  -c, --cfg PATH          Path to YAML file defining config overrides.
  -i, --input DIRECTORY   Path to checkpoint directory generated by training.
                          [required]
  -a, --annotations FILE  Path to CSV file containing annotations or ground
                          truth).  [required]
  -o, --output DIRECTORY  Path to output directory.  [required]
  --help                  Show this message and exit.
```
### britekit rpt-iou
```
Usage: britekit rpt-iou [OPTIONS]

  Measure temporal localization quality using Intersection-over-Union (IoU).

  Computes IoU between predicted labels and ground-truth annotations across a
  range of score thresholds. Annotations may be incomplete: if a class is
  annotated in a recording, all occurrences of that class are annotated, but
  other classes may be present without annotation. Only annotated (recording,
  class) pairs are scored.

  For each threshold, overlapping annotations and labels are grouped into
  connected components. Each component yields one IoU score (intersection /
  union of the combined intervals). Isolated annotations and isolated labels
  each score 0. The total IoU is the mean of all scores.

  Held-out IoU selects a threshold for each recording using all other
  recordings. It maximizes mean component IoU over distinct scores from
  annotated pairs in those recordings, choosing the highest threshold on ties.
  The report pools all held-out components and lists each cutoff and score in
  recordings.csv. At least two annotated recordings must have scores. Export
  scores with -m 0 to include the full range. Only threshold selection is cross-
  validated.

  Maximum IoU, its optimal threshold (lowest on ties), and IoU AUC use the
  configured threshold grid. The grid does not limit held-out selection.

Options:
  -c, --cfg PATH          Path to YAML file defining config overrides.
  -a, --annotations FILE  Path to CSV file containing ground truth annotations.
                          [required]
  -l, --labels TEXT       Directory containing inference output (CSV file or
                          Audacity label files).  [required]
  -o, --output DIRECTORY  Path to output directory.  [required]
  --start FLOAT           Lowest threshold on the reporting grid.  [default:
                          0.0]
  --end FLOAT             Highest threshold on the reporting grid.  [default:
                          1.0]
  --incr FLOAT            Reporting grid increment.  [default: 0.01]
  --t1 FLOAT              First fixed threshold to report in summary and
                          recordings.csv.  [default: 0.6]
  --t2 FLOAT              Second fixed threshold to report in summary and
                          recordings.csv.  [default: 0.8]
  --debug                 If specified, turn on debug logging.
  --help                  Show this message and exit.
```
### britekit rpt-labels
```
Usage: britekit rpt-labels [OPTIONS]

  Summarize the output of an inference run.

  This command processes inference results (from CSV files or Audacity labels)
  and generates summary reports showing the total duration of detections per
  class and per recording. It filters results by confidence threshold and
  removes overlapping detections to provide clean statistics.

  The reports help understand model performance and detection patterns across
  different recordings and classes.

Options:
  -l, --labels TEXT       Directory containing inference output (CSV file or
                          Audacity label files).  [required]
  -o, --output DIRECTORY  Directory to store output reports.  [required]
  -m, --min_score FLOAT   Ignore scores below this threshold.
  --help                  Show this message and exit.
```
### britekit rpt-test
```
Usage: britekit rpt-test [OPTIONS]

  Generate comprehensive test metrics and reports comparing model predictions to
  ground truth.

  This command evaluates model performance by comparing inference results
  against ground truth annotations. It supports three granularity levels: -
  "recording": Evaluate at the recording level (presence/absence) - "block":
  Evaluate at the block level (presence/absence per block) - "segment": Evaluate
  at the segment level (detailed temporal alignment)

  The command generates detailed performance metrics including precision,
  recall, F1 scores, and various visualization plots to help understand model
  behavior.

  The pr_per_threshold_combined CSV and PNG average annotated macro and trained
  micro metrics at each shared score. The summary gives the lowest threshold
  meeting each combined precision target, its recall and class coverage.
  Annotated classes with no predictions count toward recall only.

Options:
  -c, --cfg PATH                  Path to YAML file defining config overrides.
  -g, --granularity TEXT          Test annotation and reporting granularity
                                  ("recording", "block" or "segment"). Default =
                                  "segment".
  -a, --annotations FILE          Path to CSV file containing annotations or
                                  ground truth).  [required]
  -l, --labels TEXT               Directory containing Audacity labels. If a
                                  subdirectory of recordings directory, only the
                                  subdirectory name is needed.  [required]
  -o, --output DIRECTORY          Path to output directory.  [required]
  -r, --recordings DIRECTORY      Recordings directory. Default is directory
                                  containing annotations file.
  -m, --min_score FLOAT           Provide detailed reports for this threshold.
  -b, --block INTEGER             Block size in seconds, when granularity=block
                                  (default=60).
  --precision FLOAT               For granularity=recording, report TP seconds
                                  at this precision (default=.95).
  --min-segments INTEGER RANGE    Minimum positive segments per class for macro
                                  PR-AUC, its combined score, and the macro
                                  component of PW-AUC. Segment tests only. Micro
                                  and per-class scores are unchanged.  [x>=1]
  --save-matrices / --skip-matrices
                                  Write intermediate y_true/y_pred matrix CSVs
                                  for segment tests (default: enabled).
  --help                          Show this message and exit.
```
### britekit search
```
Usage: britekit search [OPTIONS]

  Search a database for spectrograms similar to a specified one.

  This command extracts a spectrogram from a given audio file at a specified
  offset, then searches through a database of spectrograms to find the most
  similar ones based on embedding similarity. Results are plotted and saved to
  the output directory.

Options:
  -c, --cfg PATH          Path to YAML file defining config overrides.
  -d, --db FILE           Path to the database. Defaults to value of
                          cfg.train.training_db.
  --name TEXT             Class name  [required]
  --dist FLOAT            Exclude results with distance greater than this.
                          Default = .5.
  --exp FLOAT             Raise spectrograms to this exponent to show background
                          sounds. Default = .5.
  --num INTEGER           Only plot up to this many spectrograms. Default = 200.
  -o, --output DIRECTORY  Path to output directory.  [required]
  -i, --input FILE        Path to recording containing spectrogram to search
                          for.  [required]
  --offset FLOAT          Offset in seconds of spectrogram to search for.
                          Default = 0.
  -x, --exclude FILE      If specified, exclude spectrograms that exist in this
                          database.
  --name2 TEXT            If --exclude is specified, this is class name in
                          exclude database. Default is the search class name.
  --sgroup TEXT           Spectrogram group name. Defaults to 'default'.
  --dims                  If specified, show seconds on x-axis and frequencies
                          on y-axis.
  --help                  Show this message and exit.
```
### britekit teacher-targets
```
Usage: britekit teacher-targets [OPTIONS] TRAIN_PICKLE_PATH

  Generate segment and frame targets from a checkpoint or ensemble.

  The input is an indexed training store or a legacy training pickle with stable
  segment IDs. Stored spectrograms must match the teachers' source
  representation. Linear features are converted to dB per teacher when its
  checkpoint requests it, using its power, top_db, and db_power settings,
  without training augmentation. Each checkpoint must cover the store classes.
  Outputs are selected in store order. For an ensemble directory, probabilities
  are averaged across all checkpoints. Targets are written batch by batch into a
  new indexed store directory. Segment arrays use float32; optional SED frame
  arrays use float16. The output directory must not already exist. Calibration
  and application-level filtering are not applied. The manifest reports peak
  exported scores on labeled positives when training labels are supplied.

Options:
  --checkpoints PATH          Teacher checkpoint or directory containing an
                              ensemble.  [required]
  -o, --output DIRECTORY      New indexed teacher-target store directory (must
                              not exist).  [required]
  -c, --cfg FILE              Path to YAML configuration overrides.
  --batch-size INTEGER RANGE  [default: 256; x>=1]
  --device [cpu|cuda|mps]
  --classes FILE              Class CSV with a Code column matching the training
                              pickle's class set.
  --map-code OLD=NEW          Map a checkpoint code to a training code, e.g.
                              BADO=BAOW. Repeat as needed.
  --clip FLOAT RANGE          Zero final segment and frame scores at or below
                              this value after any --hard conversion. Use 0 to
                              disable.  [default: 0.0; 0<=x<=1]
  --hard FLOAT RANGE          Threshold averaged clip and frame probabilities at
                              this value (default: soft).  [0<=x<=1]
  --help                      Show this message and exit.
```
### britekit train
```
Usage: britekit train [OPTIONS]

  Train a bioacoustic recognition model using the specified configuration.

  This command initiates the complete training pipeline for a bioacoustic model.
  It loads training data from a pickle or indexed store, configures the model
  architecture, and runs the training process with the specified
  hyperparameters. The training includes validation, checkpointing, and progress
  monitoring.

  Training progress is displayed in real-time, and model checkpoints are saved
  automatically. The final trained model can be used for inference and
  evaluation.

Options:
  -c, --cfg PATH          Path to YAML file defining config overrides.
  --prefix TEXT           Optional prefix to add to checkpoint names.
  --seed INTEGER          Integer seed.
  --frame-labels PATH     Path to frame-label pickle or indexed store for SED
                          training.
  --teacher-targets PATH  Path to teacher-target pickle or indexed store for
                          distillation.
  --help                  Show this message and exit.
```
### britekit tune
```
Usage: britekit tune [OPTIONS]

  Find and print the best hyperparameter settings based on exhaustive or random
  search.

  This command performs hyperparameter optimization by training models with
  different parameter combinations and evaluating them using the specified
  metric. It can perform either exhaustive search (testing all combinations) or
  random search (testing a specified number of random combinations). To tune
  spectrogram settings, the --extract CLI flag or API parameter specifies that
  new spectrograms will be extracted before training. To tune inference
  settings, the --notrain CLI flag (skip_training API parameter) specifies that
  training will be skipped.

  The param_path specifies a YAML file that defines the parameters to be tuned,
  as described in the README.

Options:
  -c, --cfg PATH                  Path to YAML file defining config overrides.
  -p, --param PATH                Path to YAML file defining hyperparameters to
                                  tune.
  -o, --output DIRECTORY          Path to output directory.  [required]
  -a, --annotations FILE          Path to CSV file containing annotations or
                                  ground truth).  [required]
  -m, --metric [macro_pr|micro_pr|macro_roc|micro_roc|combo_pr|combo_roc]
                                  Metric used to compare runs. Macro-averaging
                                  uses annotated classes only, but micro-
                                  averaging uses all classes. The combo metrics
                                  are averages of micro and macro.
  -r, --recordings DIRECTORY      Recordings directory. Default is directory
                                  containing annotations file.
  --log DIRECTORY                 Training log directory.
  --trials INTEGER                If specified, run this many random trials.
                                  Otherwise do an exhaustive search.
  --runs INTEGER                  Use the average score of this many runs in
                                  each case. Default = 1.
  --extract                       Extract new spectrograms before training, to
                                  tune spectrogram parameters.
  --notrain                       Iterate on inference only, using checkpoints
                                  from the last training run.
  --classes TEXT                  Path to CSV containing class names for extract
                                  option. Default is all classes.
  --help                          Show this message and exit.
```
### britekit wav2mp3
```
Usage: britekit wav2mp3 [OPTIONS]

  Convert uncompressed audio files to MP3 format and replace the originals.

  This command processes all uncompressed audio files in a directory and
  converts them to MP3 format using FFmpeg. Supported input formats include
  FLAC, WAV, WMA, AIFF, and other uncompressed audio formats. After successful
  conversion, the original files are deleted to save disk space.

  The conversion uses a 192k bitrate for good quality while maintaining
  reasonable file sizes. This is useful for standardizing audio formats and
  reducing storage requirements for large audio datasets.

Options:
  --dir DIRECTORY  Path to directory containing recordings.  [required]
  --sr INTEGER     Output sampling rate (default = 32000).
  --help           Show this message and exit.
```
### britekit xeno
```
Usage: britekit xeno [OPTIONS]

  Download bird song recordings from Xeno-Canto database.

  This command uses the Xeno-Canto API v3 to search for and download audio
  recordings of bird songs. The API requires authentication via an API key.
  Recordings are downloaded as MP3 files and saved to the specified output
  directory.

  To get an API key, register as a Xeno-Canto user and check your account page.
  Then specify the key in the --key argument, or set the environment variable
  XCKEY=<key>.

Options:
  --key TEXT               Xeno-Canto API key.
  --name TEXT              Species name.  [required]
  -o, --output DIRECTORY   Output directory.  [required]
  --max INTEGER            Maximum total recordings, including existing valid XC
                           files. Default = 500; <=0 is unlimited.
  --workers INTEGER RANGE  Concurrent audio downloads.  [default: 4; x>=1]
  --nolic                  Specify this flag to ignore the licence. By default,
                           exclude if licence is BY-NC-ND.
  --sci                    Specify this flag when using a scientific name rather
                           than a common name.
  --seen                   Specify this flag to download only if animal-
                           seen=yes.
  --help                   Show this message and exit.
```
### britekit youtube
```
Usage: britekit youtube [OPTIONS]

  Download an audio recording from Youtube, given a Youtube ID.

Options:
  --id TEXT               Youtube ID.  [required]
  -o, --output DIRECTORY  Output directory.  [required]
  --sr INTEGER            Output sampling rate (default = 32000).
  --help                  Show this message and exit.
```
