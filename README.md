### General
This repository provides the code and example data used to calculate the natural language generation (nlg) and clinical efficacy (ce) evaluation metrics for medical report generation, as used in our publication ```Curating Clinical CT Data for Report Generation: An Open Pipeline and Multi-Model Evaluation```.

### Preparation
**Step 1:** Create a conda environment and install the required dependencies
```
conda create -n eval python=3.12 pip -y
conda activate eval
```
```
pip install -r requirements.txt
```

**Step 2:** Download the pretrained text classifier ```RadBertClassifier.pth``` from [CT-RATE](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE/blob/main/models/RadBertClassifier.pth) and copy it into the folder ```classifier/```


The resulting directory structure should look as follows:

```
evaluation/
├── README.md
├── classifier
│   ├── RadBertClassifier.pth
│   └── model.py
├── compute_ce_metrics.py
├── compute_nlg_metrics.py
├── example_data
│   ├── labels_ground_truth.csv
│   ├── reports_ground_truth.csv
│   └── reports_predicted.csv
└── requirements.txt
```

### Run evaluation
Run the natural language generation (nlg) evaluation on the example data with the command:
```
python3 compute_nlg_metrics.py --reports-gt example_data/reports_ground_truth.csv --reports-pred example_data/reports_predicted.csv
```

Run the clinical efficacy (ce) evaluation on the example data with the command:
```
python3 compute_ce_metrics.py --labels-gt example_data/labels_ground_truth.csv --reports-pred example_data/reports_predicted.csv
```

**Note:** Verify correct execution by comparing ground truth reports with themselves in the nlg evaluation and ground truth labels with ground
truth reports in the ce evaluation!
