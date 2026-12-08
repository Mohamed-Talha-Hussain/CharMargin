CharMargin: separate 11-class exploratory extension

Purpose: examine the same routing algorithm on a broader task after the three-class experiment selected zero routing. This is a new experiment, not a replacement or independent replication of the old task. Preserve both results, regardless of outcome. No claims of general superiority. Selection is motivated by the earlier result, not by predictions from the new task.

Data: Larson et al. (2019), An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction, https://aclanthology.org/D19-1131/ ; UCI CLINC150 https://doi.org/10.24432/C5MP58 ; original repository https://github.com/clinc/oos-eval . Supplied CC BY 3.0 Unported license included. Text unchanged; custom selection and NONE relabeling. 100/20/30 per class, 11 classes, original train/val/test splits. All earlier CLINC three-class data and candidate-review texts excluded by normalized exact match. No semantic deduplication or independent human review; source labels are used. This is not official full CLINC150 evaluation. Earlier synthetic data are not used. No expense-reporting class. The two credit-limit intents are not expense logging.

Protocol fixed before new training: ten named supported intents in five pairs and NONE (half original OOS, half other intents). Same normalized character 3–5 grams, frozen LFM embeddings, balanced one-vs-rest logistic heads, 130 gradient updates, learning rate .8, L2 .01. Validation threshold grid 0.00–1.00 in .01 steps, maximum 25% routing on validation, minimize errors + false activations, ties by fewer calls then smaller threshold. Test uses frozen threshold, not retuned. Test reports accuracy, macro-F1, false activations, latency, embedding calls and exact paired McNemar p-values (unadjusted). Client timing includes HTTP, with rotated order; one run, no RAM or energy measurements. No model prediction used for data selection. Do not inspect test predictions to modify model and call a rerun independent. No mandatory positive routing result.

Use the same LFM model/server configuration as previous experiment. Check the actual process and model identity, not only embedding dimension. Start a new server only if needed. Run in this directory:
sha256sum ~/models/lfm.gguf > model_sha256.txt
llama-server --version > engine_version.txt 2>&1
curl -fsS http://127.0.0.1:8081/v1/models > server_models.json
ps -ef | grep '[l]lama-server' > server_process.txt
uname -a > device_info.txt
python run_clinc11.py train
python run_clinc11.py test

Send clinc11_snapshot.json, clinc11_results.json and environment records. Preserve the actual model server launch command separately if ps truncates it. Review the source label definitions and dataset provenance before execution, document ambiguities rather than selectively removing failures. Do not overwrite existing results. The larger standard-library training workload may take substantially longer on Android. Code verified locally with syntax and mocked endpoint smoke test only; real LFM inference must run on your device.
