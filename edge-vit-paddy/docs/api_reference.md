# API & Module Reference

## 1. `src.data`
- **`PaddyDiseaseDataset(root_dir, config, transform)`**: PyTorch Dataset filtering Phase A classes.
- **`preprocess_single(image, config, return_batch=True)`**: Prepares a single PIL image or ndarray for inference.
- **`build_dataloaders(config)`**: Creates training and validation DataLoaders with augmentation.

## 2. `src.models`
- **`ResNetExtractor(pretrained=True, frozen_layers=0)`**: CNN feature extractor producing $(B, 512, 7, 7)$.
- **`ViTEncoder(...)`**: Vision transformer operating on spatial patches.
- **`HybridViTModel(config)`**: End-to-end hybrid architecture with dynamic head.
- **`build_model(config)`**: Model factory initializing architecture on target device.

## 3. `src.optimization`
- **`export_to_onnx(model, output_path, image_size=224)`**: Exports PyTorch model to ONNX.
- **`quantize_dynamic_int8(input_path, output_path)`**: Quantizes FP32 ONNX weights to INT8.
- **`apply_l1_unstructured_pruning(model, amount=0.3)`**: Pruning utility for CNN weights.

## 4. `src.inference`
- **`ONNXInferenceEngine(model_path, config, providers)`**: Fast edge execution engine.
  - `predict(image_input)` -> `{"predicted_class", "confidence", "probabilities", "inference_time_ms"}`

## 5. `src.services`
- **`PredictionService(config, log_to_db=True)`**: Full pipeline coordinating inference, remediation, and database logging.
- **`get_remediation_guide(predicted_class, confidence)`**: Agronomic rule engine.
- **`ReportService`**: Session and global analytics generation.

## 6. `db`
- **`init_database()`**: Creates schema in PostgreSQL / SQLite.
- **`get_db()`**: Context manager yielding a SQLAlchemy session.
- **`create_prediction(...)`**, **`get_predictions(...)`**, **`get_statistics(...)`**: Database CRUD methods.
