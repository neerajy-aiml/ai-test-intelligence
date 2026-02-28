# 🤖 AI-Powered Test Automation Intelligence Platform

[![CI/CD Pipeline](https://github.com/neerajy007/ai-test-intelligence/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/neerajy007/ai-test-intelligence/actions)
[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![Java](https://img.shields.io/badge/Java-11+-orange.svg)](https://java.com)
[![Azure AI](https://img.shields.io/badge/Azure-AI-0078D4.svg)](https://azure.microsoft.com/en-us/products/ai-services)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> A smart QA system that leverages Machine Learning to **predict test failures**, **auto-generate test cases** using Azure OpenAI, and provides **MLOps pipelines** for continuous model improvement.

---

## 🎯 Features

- 🔮 **Test Failure Prediction** — ML model predicts which tests are likely to fail before execution
- 🧠 **AI Test Case Generator** — Azure OpenAI auto-generates test cases from requirements
- 📊 **Test Intelligence Dashboard** — Streamlit dashboard with real-time insights
- ⚙️ **MLOps Pipeline** — Automated model training, versioning, and deployment
- 🔁 **CI/CD Integration** — GitHub Actions pipeline for automated testing and deployment
- ☁️ **Azure ML** — Cloud-based model deployment and monitoring

---

## 🏗️ Architecture

```
Requirements/Test Data
        │
        ▼
┌─────────────────┐     ┌──────────────────┐
│  Azure OpenAI   │────▶│  Test Case Gen   │
│  (GPT-4)        │     │  (Python)        │
└─────────────────┘     └────────┬─────────┘
                                 │
                                 ▼
┌─────────────────┐     ┌──────────────────┐
│  ML Failure     │────▶│  Java Selenium   │
│  Predictor      │     │  Framework       │
└─────────────────┘     └────────┬─────────┘
                                 │
                                 ▼
                        ┌──────────────────┐
                        │  MLOps Pipeline  │
                        │  + Dashboard     │
                        └──────────────────┘
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| ML Model | Python, Scikit-learn, Pandas |
| AI Generation | Azure OpenAI (GPT-4) |
| Test Automation | Java 11, Selenium, TestNG |
| MLOps | Azure ML, Docker, MLflow |
| CI/CD | GitHub Actions |
| Dashboard | Streamlit |
| Data | CSV, Azure Blob Storage |

---

## 📁 Project Structure

```
ai-test-intelligence/
├── .github/workflows/        # CI/CD pipelines
├── data/                     # Test datasets
├── ml-models/                # ML training & prediction
│   ├── failure_predictor.py
│   ├── test_generator.py
│   └── model_trainer.py
├── automation-framework/     # Java Selenium framework
│   └── src/main/java/...
├── azure-ai/                 # Azure AI integration
├── mlops/                    # MLOps pipeline
├── reports/                  # Dashboard & reports
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10+
- Java 11+
- Maven 3.8+
- Azure Account (for Azure AI features)
- Docker (optional)

### 1. Clone the Repository
```bash
git clone https://github.com/neerajy007/ai-test-intelligence.git
cd ai-test-intelligence
```

### 2. Python Setup
```bash
pip install -r requirements.txt
```

### 3. Configure Azure AI
```bash
cp azure-ai/.env.example azure-ai/.env
# Add your Azure OpenAI credentials to .env
```

### 4. Run ML Model
```bash
python ml-models/model_trainer.py
python ml-models/failure_predictor.py
```

### 5. Run Java Automation
```bash
cd automation-framework
mvn clean test
```

### 6. Launch Dashboard
```bash
streamlit run reports/dashboard.py
```

---

## 📊 Model Performance

| Metric | Score |
|--------|-------|
| Accuracy | ~85% |
| Precision | ~83% |
| Recall | ~87% |
| F1 Score | ~85% |

---

## 🗓️ Roadmap

- [x] Project setup & structure
- [x] ML failure prediction model
- [x] Azure OpenAI test case generation
- [x] Java automation framework
- [ ] MLOps pipeline with Azure ML
- [ ] Streamlit dashboard
- [ ] Docker containerization
- [ ] Model drift monitoring

---

## 👤 Author

**Neeraj Yadav**  
QA Automation Engineer | MS CS @ Colorado State University  
[LinkedIn](https://linkedin.com/in/neerajyadav) | [GitHub](https://github.com/neerajy007)

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
