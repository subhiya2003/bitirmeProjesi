# Turkish Fake News Detection (BERTurk + SHAP)

This project implements a **Turkish fake news detection** system inspired by the paper *“Turkish Fake News Detection Using BERTurk and Explainable AI”*.

It includes:
- **Model fine-tuning** with Hugging Face Transformers (BERTurk / Turkish BERT)
- **Evaluation** (Accuracy / Precision / Recall / F1)
- **Explainability** using **SHAP** token-level contributions
- **Web UI** (Gradio) for interactive predictions + explanations

## Project structure (rebuilt)

```
project/
  apps/
    gradio_app.py
  scripts/
    train.py
    evaluate.py
  src/
    turkish_fake_news/
      __init__.py
      config.py
      data.py
      model.py
      explain.py
  models/
    README.md
  TurkishFakeNewsDataset-master/
    ...
```

## Setup

Create a virtual environment, then install dependencies:

```bash
pip install -r requirements.txt
```

## Train

By default this uses the dataset already in this repo:
`TurkishFakeNewsDataset-master/TurkishFakeNewsDataset-master/Clean/{Fake,Real}`.

```bash
python scripts/train.py --output_dir models/best_model
```

## Evaluate

```bash
python scripts/evaluate.py --model_dir models/best_model
```

## Run the web app (Gradio)

```bash
python apps/gradio_app.py --model_dir models/best_model
```





