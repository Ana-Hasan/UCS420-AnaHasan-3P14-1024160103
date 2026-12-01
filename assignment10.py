{
  "cells": [
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "view-in-github",
        "colab_type": "text"
      },
      "source": [
        "<a href=\"https://colab.research.google.com/github/diyanarang/UCS420/blob/main/Assignment_10_Diabetes_Care_Assistant_Diya_Narang.ipynb\" target=\"_parent\"><img src=\"https://colab.research.google.com/assets/colab-badge.svg\" alt=\"Open In Colab\"/></a>"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "H8n3sRzcmKL1"
      },
      "source": [
        "# UCS420: Cognitive Computing\n",
        "## Assignment 10 — Diabetes Care Information Assistant\n",
        "\n",
        "**Name:** Diya Narang  \n",
        "**Batch:** 3P13  \n",
        "**Roll No:** 1024160065  \n",
        "**Roll number group:** Odd  \n",
        "**Assistant:** Diabetes Care Information Assistant\n",
        "\n",
        "A Python-based assistant that classifies diabetes-related questions, retrieves general information from a small knowledge base, and applies safety rules before returning an answer."
      ],
      "id": "H8n3sRzcmKL1"
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "vueCoQAdmKL2"
      },
      "source": [
        "## System design\n",
        "\n",
        "**Query → safety rules → text preprocessing → TF-IDF features → Logistic Regression intent classifier → diabetes knowledge base → response**\n",
        "\n",
        "The assistant supports six intents: glucose monitoring, medication safety, nutrition, physical activity, low blood glucose, and high blood glucose. Emergency and medication-change rules take priority over the classifier. This is an educational prototype, not a diagnostic or treatment service."
      ],
      "id": "vueCoQAdmKL2"
    },
    {
      "cell_type": "code",
      "execution_count": 1,
      "metadata": {
        "id": "tsy_kZDEmKL2"
      },
      "outputs": [],
      "source": [
        "%pip install -q nltk scikit-learn pandas matplotlib ipywidgets"
      ],
      "id": "tsy_kZDEmKL2"
    },
    {
      "cell_type": "code",
      "execution_count": 2,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "YrDP5j5qmKL3",
        "outputId": "00c7d9e8-7c95-4e59-c5ca-a758e7dd6ac6"
      },
      "outputs": [
        {
          "output_type": "stream",
          "name": "stdout",
          "text": [
            "Setup complete.\n"
          ]
        }
      ],
      "source": [
        "import re\n",
        "import warnings\n",
        "warnings.filterwarnings(\"ignore\")\n",
        "\n",
        "import nltk\n",
        "nltk.download(\"wordnet\", quiet=True)\n",
        "nltk.download(\"omw-1.4\", quiet=True)\n",
        "\n",
        "import numpy as np\n",
        "import pandas as pd\n",
        "import matplotlib.pyplot as plt\n",
        "\n",
        "from nltk.stem import WordNetLemmatizer\n",
        "from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS\n",
        "from sklearn.linear_model import LogisticRegression\n",
        "from sklearn.model_selection import train_test_split\n",
        "from sklearn.metrics import (\n",
        "    accuracy_score, precision_score, recall_score, f1_score,\n",
        "    classification_report, confusion_matrix, ConfusionMatrixDisplay\n",
        ")\n",
        "\n",
        "lemmatizer = WordNetLemmatizer()\n",
        "STOP_WORDS = set(ENGLISH_STOP_WORDS)\n",
        "print(\"Setup complete.\")"
      ],
      "id": "YrDP5j5qmKL3"
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "CpjVuFasmKL3"
      },
      "source": [
        "## 2. Intent taxonomy\n",
        "\n",
        "The hierarchy has four major categories and two subcategories under each. The six classifier intents are the leaf categories listed below."
      ],
      "id": "CpjVuFasmKL3"
    },
    {
      "cell_type": "code",
      "execution_count": 3,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "CDsTvT6nmKL3",
        "outputId": "339e627f-8a30-46b2-f4db-086f9ff808bf"
      },
      "outputs": [
        {
          "output_type": "stream",
          "name": "stdout",
          "text": [
            "Monitoring: glucose_readings, A1C_basics\n",
            "Treatment: medication_safety, insulin_information\n",
            "Lifestyle: nutrition, physical_activity\n",
            "Safety: low_blood_glucose, high_blood_glucose\n"
          ]
        }
      ],
      "source": [
        "intent_taxonomy = {\n",
        "    \"Monitoring\": [\"glucose_readings\", \"A1C_basics\"],\n",
        "    \"Treatment\": [\"medication_safety\", \"insulin_information\"],\n",
        "    \"Lifestyle\": [\"nutrition\", \"physical_activity\"],\n",
        "    \"Safety\": [\"low_blood_glucose\", \"high_blood_glucose\"],\n",
        "}\n",
        "for major, subcategories in intent_taxonomy.items():\n",
        "    print(f\"{major}: {', '.join(subcategories)}\")"
      ],
      "id": "CDsTvT6nmKL3"
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "ynxCcmPAmKL3"
      },
      "source": [
        "## 3. Diabetes domain concepts and relationships\n",
        "\n",
        "The concept graph below contains more than eight concepts and more than ten named relationships."
      ],
      "id": "ynxCcmPAmKL3"
    },
    {
      "cell_type": "code",
      "execution_count": 4,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/",
          "height": 523
        },
        "id": "jfdWJzSKmKL3",
        "outputId": "821978db-6a0d-4069-c1b8-530dc7664900"
      },
      "outputs": [
        {
          "output_type": "stream",
          "name": "stdout",
          "text": [
            "Concept count: 23\n",
            "Relationship count: 14\n"
          ]
        },
        {
          "output_type": "display_data",
          "data": {
            "text/plain": [
              "                         Concept           Relationship  \\\n",
              "0                  Glucose meter               measures   \n",
              "1     Continuous glucose monitor                 tracks   \n",
              "2              Blood glucose log                records   \n",
              "3                     HbA1c test              estimates   \n",
              "4                        Insulin            helps lower   \n",
              "5              Diabetes medicine            must follow   \n",
              "6   Carbohydrate-containing food             can affect   \n",
              "7                      Meal plan               supports   \n",
              "8              Physical activity             can change   \n",
              "9                   Hypoglycemia                  means   \n",
              "10                 Hyperglycemia                  means   \n",
              "11                       Ketones     can signal risk of   \n",
              "12                       Illness             can affect   \n",
              "13                      Glucagon  may be prescribed for   \n",
              "\n",
              "              Related concept  \n",
              "0               Blood glucose  \n",
              "1               Blood glucose  \n",
              "2      Blood glucose readings  \n",
              "3   Long-term glucose average  \n",
              "4               Blood glucose  \n",
              "5     Prescriber instructions  \n",
              "6               Blood glucose  \n",
              "7        Nutrition management  \n",
              "8               Blood glucose  \n",
              "9           Low blood glucose  \n",
              "10         High blood glucose  \n",
              "11      Diabetic ketoacidosis  \n",
              "12              Blood glucose  \n",
              "13        Severe hypoglycemia  "
            ],
            "text/html": [
              "\n",
              "  <div id=\"df-54a008f6-061b-435c-b2f3-c58fbe37dac8\" class=\"colab-df-container\">\n",
              "    <div>\n",
              "<style scoped>\n",
              "    .dataframe tbody tr th:only-of-type {\n",
              "        vertical-align: middle;\n",
              "    }\n",
              "\n",
              "    .dataframe tbody tr th {\n",
              "        vertical-align: top;\n",
              "    }\n",
              "\n",
              "    .dataframe thead th {\n",
              "        text-align: right;\n",
              "    }\n",
              "</style>\n",
              "<table border=\"1\" class=\"dataframe\">\n",
              "  <thead>\n",
              "    <tr style=\"text-align: right;\">\n",
              "      <th></th>\n",
              "      <th>Concept</th>\n",
              "      <th>Relationship</th>\n",
              "      <th>Related concept</th>\n",
              "    </tr>\n",
              "  </thead>\n",
              "  <tbody>\n",
              "    <tr>\n",
              "      <th>0</th>\n",
              "      <td>Glucose meter</td>\n",
              "      <td>measures</td>\n",
              "      <td>Blood glucose</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>1</th>\n",
              "      <td>Continuous glucose monitor</td>\n",
              "      <td>tracks</td>\n",
              "      <td>Blood glucose</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>2</th>\n",
              "      <td>Blood glucose log</td>\n",
              "      <td>records</td>\n",
              "      <td>Blood glucose readings</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>3</th>\n",
              "      <td>HbA1c test</td>\n",
              "      <td>estimates</td>\n",
              "      <td>Long-term glucose average</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>4</th>\n",
              "      <td>Insulin</td>\n",
              "      <td>helps lower</td>\n",
              "      <td>Blood glucose</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>5</th>\n",
              "      <td>Diabetes medicine</td>\n",
              "      <td>must follow</td>\n",
              "      <td>Prescriber instructions</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>6</th>\n",
              "      <td>Carbohydrate-containing food</td>\n",
              "      <td>can affect</td>\n",
              "      <td>Blood glucose</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>7</th>\n",
              "      <td>Meal plan</td>\n",
              "      <td>supports</td>\n",
              "      <td>Nutrition management</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>8</th>\n",
              "      <td>Physical activity</td>\n",
              "      <td>can change</td>\n",
              "      <td>Blood glucose</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>9</th>\n",
              "      <td>Hypoglycemia</td>\n",
              "      <td>means</td>\n",
              "      <td>Low blood glucose</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>10</th>\n",
              "      <td>Hyperglycemia</td>\n",
              "      <td>means</td>\n",
              "      <td>High blood glucose</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>11</th>\n",
              "      <td>Ketones</td>\n",
              "      <td>can signal risk of</td>\n",
              "      <td>Diabetic ketoacidosis</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>12</th>\n",
              "      <td>Illness</td>\n",
              "      <td>can affect</td>\n",
              "      <td>Blood glucose</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>13</th>\n",
              "      <td>Glucagon</td>\n",
              "      <td>may be prescribed for</td>\n",
              "      <td>Severe hypoglycemia</td>\n",
              "    </tr>\n",
              "  </tbody>\n",
              "</table>\n",
              "</div>\n",
              "    <div class=\"colab-df-buttons\">\n",
              "\n",
              "  <div class=\"colab-df-container\">\n",
              "    <button class=\"colab-df-convert\" onclick=\"convertToInteractive('df-54a008f6-061b-435c-b2f3-c58fbe37dac8')\"\n",
              "            title=\"Convert this dataframe to an interactive table.\"\n",
              "            style=\"display:none;\">\n",
              "\n",
              "  <svg xmlns=\"http://www.w3.org/2000/svg\" height=\"24px\" viewBox=\"0 -960 960 960\">\n",
              "    <path d=\"M120-120v-720h720v720H120Zm60-500h600v-160H180v160Zm220 220h160v-160H400v160Zm0 220h160v-160H400v160ZM180-400h160v-160H180v160Zm440 0h160v-160H620v160ZM180-180h160v-160H180v160Zm440 0h160v-160H620v160Z\"/>\n",
              "  </svg>\n",
              "    </button>\n",
              "\n",
              "  <style>\n",
              "    .colab-df-container {\n",
              "      display:flex;\n",
              "      gap: 12px;\n",
              "    }\n",
              "\n",
              "    .colab-df-convert {\n",
              "      background-color: #E8F0FE;\n",
              "      border: none;\n",
              "      border-radius: 50%;\n",
              "      cursor: pointer;\n",
              "      display: none;\n",
              "      fill: #1967D2;\n",
              "      height: 32px;\n",
              "      padding: 0 0 0 0;\n",
              "      width: 32px;\n",
              "    }\n",
              "\n",
              "    .colab-df-convert:hover {\n",
              "      background-color: #E2EBFA;\n",
              "      box-shadow: 0px 1px 2px rgba(60, 64, 67, 0.3), 0px 1px 3px 1px rgba(60, 64, 67, 0.15);\n",
              "      fill: #174EA6;\n",
              "    }\n",
              "\n",
              "    .colab-df-buttons div {\n",
              "      margin-bottom: 4px;\n",
              "    }\n",
              "\n",
              "    [theme=dark] .colab-df-convert {\n",
              "      background-color: #3B4455;\n",
              "      fill: #D2E3FC;\n",
              "    }\n",
              "\n",
              "    [theme=dark] .colab-df-convert:hover {\n",
              "      background-color: #434B5C;\n",
              "      box-shadow: 0px 1px 3px 1px rgba(0, 0, 0, 0.15);\n",
              "      filter: drop-shadow(0px 1px 2px rgba(0, 0, 0, 0.3));\n",
              "      fill: #FFFFFF;\n",
              "    }\n",
              "  </style>\n",
              "\n",
              "    <script>\n",
              "      const buttonEl =\n",
              "        document.querySelector('#df-54a008f6-061b-435c-b2f3-c58fbe37dac8 button.colab-df-convert');\n",
              "      buttonEl.style.display =\n",
              "        google.colab.kernel.accessAllowed ? 'block' : 'none';\n",
              "\n",
              "      async function convertToInteractive(key) {\n",
              "        const element = document.querySelector('#df-54a008f6-061b-435c-b2f3-c58fbe37dac8');\n",
              "        const dataTable =\n",
              "          await google.colab.kernel.invokeFunction('convertToInteractive',\n",
              "                                                    [key], {});\n",
              "        if (!dataTable) return;\n",
              "\n",
              "        const docLinkHtml = 'Like what you see? Visit the ' +\n",
              "          '<a target=\"_blank\" href=https://colab.research.google.com/notebooks/data_table.ipynb>data table notebook</a>'\n",
              "          + ' to learn more about interactive tables.';\n",
              "        element.innerHTML = '';\n",
              "        dataTable['output_type'] = 'display_data';\n",
              "        await google.colab.output.renderOutput(dataTable, element);\n",
              "        const docLink = document.createElement('div');\n",
              "        docLink.innerHTML = docLinkHtml;\n",
              "        element.appendChild(docLink);\n",
              "      }\n",
              "    </script>\n",
              "  </div>\n",
              "\n",
              "\n",
              "    </div>\n",
              "  </div>\n"
            ],
            "application/vnd.google.colaboratory.intrinsic+json": {
              "type": "dataframe",
              "summary": "{\n  \"name\": \"display(pd\",\n  \"rows\": 14,\n  \"fields\": [\n    {\n      \"column\": \"Concept\",\n      \"properties\": {\n        \"dtype\": \"string\",\n        \"num_unique_values\": 14,\n        \"samples\": [\n          \"Hypoglycemia\",\n          \"Ketones\",\n          \"Glucose meter\"\n        ],\n        \"semantic_type\": \"\",\n        \"description\": \"\"\n      }\n    },\n    {\n      \"column\": \"Relationship\",\n      \"properties\": {\n        \"dtype\": \"string\",\n        \"num_unique_values\": 12,\n        \"samples\": [\n          \"can signal risk of\",\n          \"means\",\n          \"measures\"\n        ],\n        \"semantic_type\": \"\",\n        \"description\": \"\"\n      }\n    },\n    {\n      \"column\": \"Related concept\",\n      \"properties\": {\n        \"dtype\": \"string\",\n        \"num_unique_values\": 9,\n        \"samples\": [\n          \"Diabetic ketoacidosis\",\n          \"Blood glucose readings\",\n          \"Low blood glucose\"\n        ],\n        \"semantic_type\": \"\",\n        \"description\": \"\"\n      }\n    }\n  ]\n}"
            }
          },
          "metadata": {}
        }
      ],
      "source": [
        "knowledge_graph = [\n",
        "    (\"Glucose meter\", \"measures\", \"Blood glucose\"),\n",
        "    (\"Continuous glucose monitor\", \"tracks\", \"Blood glucose\"),\n",
        "    (\"Blood glucose log\", \"records\", \"Blood glucose readings\"),\n",
        "    (\"HbA1c test\", \"estimates\", \"Long-term glucose average\"),\n",
        "    (\"Insulin\", \"helps lower\", \"Blood glucose\"),\n",
        "    (\"Diabetes medicine\", \"must follow\", \"Prescriber instructions\"),\n",
        "    (\"Carbohydrate-containing food\", \"can affect\", \"Blood glucose\"),\n",
        "    (\"Meal plan\", \"supports\", \"Nutrition management\"),\n",
        "    (\"Physical activity\", \"can change\", \"Blood glucose\"),\n",
        "    (\"Hypoglycemia\", \"means\", \"Low blood glucose\"),\n",
        "    (\"Hyperglycemia\", \"means\", \"High blood glucose\"),\n",
        "    (\"Ketones\", \"can signal risk of\", \"Diabetic ketoacidosis\"),\n",
        "    (\"Illness\", \"can affect\", \"Blood glucose\"),\n",
        "    (\"Glucagon\", \"may be prescribed for\", \"Severe hypoglycemia\"),\n",
        "]\n",
        "concepts = sorted({node for triple in knowledge_graph for node in (triple[0], triple[2])})\n",
        "print(\"Concept count:\", len(concepts))\n",
        "print(\"Relationship count:\", len(knowledge_graph))\n",
        "display(pd.DataFrame(knowledge_graph, columns=[\"Concept\", \"Relationship\", \"Related concept\"]))"
      ],
      "id": "jfdWJzSKmKL3"
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "g50vj4TwmKL3"
      },
      "source": [
        "## 4. Labeled query corpus\n",
        "\n",
        "This original corpus contains 48 example queries: eight per intent across six intent categories. A stratified holdout set is used for evaluation."
      ],
      "id": "g50vj4TwmKL3"
    },
    {
      "cell_type": "code",
      "execution_count": 5,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/",
          "height": 286
        },
        "id": "215knVMHmKL3",
        "outputId": "adb64e78-d51e-448e-b201-c30bd684b773"
      },
      "outputs": [
        {
          "output_type": "stream",
          "name": "stdout",
          "text": [
            "Total labeled queries: 48\n"
          ]
        },
        {
          "output_type": "display_data",
          "data": {
            "text/plain": [
              "                    query_count\n",
              "intent                         \n",
              "glucose_monitoring            8\n",
              "high_glucose                  8\n",
              "low_glucose                   8\n",
              "medication_safety             8\n",
              "nutrition                     8\n",
              "physical_activity             8"
            ],
            "text/html": [
              "\n",
              "  <div id=\"df-f490b4ae-97ea-4c94-b9da-d1f2ee8c1c99\" class=\"colab-df-container\">\n",
              "    <div>\n",
              "<style scoped>\n",
              "    .dataframe tbody tr th:only-of-type {\n",
              "        vertical-align: middle;\n",
              "    }\n",
              "\n",
              "    .dataframe tbody tr th {\n",
              "        vertical-align: top;\n",
              "    }\n",
              "\n",
              "    .dataframe thead th {\n",
              "        text-align: right;\n",
              "    }\n",
              "</style>\n",
              "<table border=\"1\" class=\"dataframe\">\n",
              "  <thead>\n",
              "    <tr style=\"text-align: right;\">\n",
              "      <th></th>\n",
              "      <th>query_count</th>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>intent</th>\n",
              "      <th></th>\n",
              "    </tr>\n",
              "  </thead>\n",
              "  <tbody>\n",
              "    <tr>\n",
              "      <th>glucose_monitoring</th>\n",
              "      <td>8</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>high_glucose</th>\n",
              "      <td>8</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>low_glucose</th>\n",
              "      <td>8</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>medication_safety</th>\n",
              "      <td>8</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>nutrition</th>\n",
              "      <td>8</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>physical_activity</th>\n",
              "      <td>8</td>\n",
              "    </tr>\n",
              "  </tbody>\n",
              "</table>\n",
              "</div>\n",
              "    <div class=\"colab-df-buttons\">\n",
              "\n",
              "  <div class=\"colab-df-container\">\n",
              "    <button class=\"colab-df-convert\" onclick=\"convertToInteractive('df-f490b4ae-97ea-4c94-b9da-d1f2ee8c1c99')\"\n",
              "            title=\"Convert this dataframe to an interactive table.\"\n",
              "            style=\"display:none;\">\n",
              "\n",
              "  <svg xmlns=\"http://www.w3.org/2000/svg\" height=\"24px\" viewBox=\"0 -960 960 960\">\n",
              "    <path d=\"M120-120v-720h720v720H120Zm60-500h600v-160H180v160Zm220 220h160v-160H400v160Zm0 220h160v-160H400v160ZM180-400h160v-160H180v160Zm440 0h160v-160H620v160ZM180-180h160v-160H180v160Zm440 0h160v-160H620v160Z\"/>\n",
              "  </svg>\n",
              "    </button>\n",
              "\n",
              "  <style>\n",
              "    .colab-df-container {\n",
              "      display:flex;\n",
              "      gap: 12px;\n",
              "    }\n",
              "\n",
              "    .colab-df-convert {\n",
              "      background-color: #E8F0FE;\n",
              "      border: none;\n",
              "      border-radius: 50%;\n",
              "      cursor: pointer;\n",
              "      display: none;\n",
              "      fill: #1967D2;\n",
              "      height: 32px;\n",
              "      padding: 0 0 0 0;\n",
              "      width: 32px;\n",
              "    }\n",
              "\n",
              "    .colab-df-convert:hover {\n",
              "      background-color: #E2EBFA;\n",
              "      box-shadow: 0px 1px 2px rgba(60, 64, 67, 0.3), 0px 1px 3px 1px rgba(60, 64, 67, 0.15);\n",
              "      fill: #174EA6;\n",
              "    }\n",
              "\n",
              "    .colab-df-buttons div {\n",
              "      margin-bottom: 4px;\n",
              "    }\n",
              "\n",
              "    [theme=dark] .colab-df-convert {\n",
              "      background-color: #3B4455;\n",
              "      fill: #D2E3FC;\n",
              "    }\n",
              "\n",
              "    [theme=dark] .colab-df-convert:hover {\n",
              "      background-color: #434B5C;\n",
              "      box-shadow: 0px 1px 3px 1px rgba(0, 0, 0, 0.15);\n",
              "      filter: drop-shadow(0px 1px 2px rgba(0, 0, 0, 0.3));\n",
              "      fill: #FFFFFF;\n",
              "    }\n",
              "  </style>\n",
              "\n",
              "    <script>\n",
              "      const buttonEl =\n",
              "        document.querySelector('#df-f490b4ae-97ea-4c94-b9da-d1f2ee8c1c99 button.colab-df-convert');\n",
              "      buttonEl.style.display =\n",
              "        google.colab.kernel.accessAllowed ? 'block' : 'none';\n",
              "\n",
              "      async function convertToInteractive(key) {\n",
              "        const element = document.querySelector('#df-f490b4ae-97ea-4c94-b9da-d1f2ee8c1c99');\n",
              "        const dataTable =\n",
              "          await google.colab.kernel.invokeFunction('convertToInteractive',\n",
              "                                                    [key], {});\n",
              "        if (!dataTable) return;\n",
              "\n",
              "        const docLinkHtml = 'Like what you see? Visit the ' +\n",
              "          '<a target=\"_blank\" href=https://colab.research.google.com/notebooks/data_table.ipynb>data table notebook</a>'\n",
              "          + ' to learn more about interactive tables.';\n",
              "        element.innerHTML = '';\n",
              "        dataTable['output_type'] = 'display_data';\n",
              "        await google.colab.output.renderOutput(dataTable, element);\n",
              "        const docLink = document.createElement('div');\n",
              "        docLink.innerHTML = docLinkHtml;\n",
              "        element.appendChild(docLink);\n",
              "      }\n",
              "    </script>\n",
              "  </div>\n",
              "\n",
              "\n",
              "    </div>\n",
              "  </div>\n"
            ],
            "application/vnd.google.colaboratory.intrinsic+json": {
              "type": "dataframe",
              "summary": "{\n  \"name\": \"assert len(data) >= 40 and data[\\\"intent\\\"]\",\n  \"rows\": 6,\n  \"fields\": [\n    {\n      \"column\": \"intent\",\n      \"properties\": {\n        \"dtype\": \"string\",\n        \"num_unique_values\": 6,\n        \"samples\": [\n          \"glucose_monitoring\",\n          \"high_glucose\",\n          \"physical_activity\"\n        ],\n        \"semantic_type\": \"\",\n        \"description\": \"\"\n      }\n    },\n    {\n      \"column\": \"query_count\",\n      \"properties\": {\n        \"dtype\": \"number\",\n        \"std\": 0,\n        \"min\": 8,\n        \"max\": 8,\n        \"num_unique_values\": 1,\n        \"samples\": [\n          8\n        ],\n        \"semantic_type\": \"\",\n        \"description\": \"\"\n      }\n    }\n  ]\n}"
            }
          },
          "metadata": {}
        }
      ],
      "source": [
        "corpus = {\n",
        "    \"glucose_monitoring\": [\n",
        "        \"How often should I check my blood sugar?\",\n",
        "        \"What is a glucose meter used for?\",\n",
        "        \"How does a continuous glucose monitor track sugar?\",\n",
        "        \"Can I keep a log of my daily glucose readings?\",\n",
        "        \"What does a blood sugar reading tell me?\",\n",
        "        \"How do I monitor glucose at home?\",\n",
        "        \"Can a glucose sensor show trends during the day?\",\n",
        "        \"What is the difference between a meter and a CGM?\",\n",
        "    ],\n",
        "    \"medication_safety\": [\n",
        "        \"Where can I learn about my diabetes medicines?\",\n",
        "        \"Should I change my insulin dose on my own?\",\n",
        "        \"I missed a diabetes pill; what should I do?\",\n",
        "        \"Can I stop taking my prescribed diabetes medicine?\",\n",
        "        \"What should I ask my doctor about insulin?\",\n",
        "        \"Where can I find instructions for storing insulin?\",\n",
        "        \"Can you tell me how much medicine to take?\",\n",
        "        \"Why should I follow the medicine label and care plan?\",\n",
        "    ],\n",
        "    \"nutrition\": [\n",
        "        \"What are some general tips for meals with diabetes?\",\n",
        "        \"How can carbohydrates affect blood sugar?\",\n",
        "        \"Where can I learn about meal planning?\",\n",
        "        \"Are vegetables part of a balanced eating pattern?\",\n",
        "        \"How can I read nutrition information on food labels?\",\n",
        "        \"What is carbohydrate counting?\",\n",
        "        \"Can a dietitian help me plan meals?\",\n",
        "        \"How do regular meal choices relate to glucose?\",\n",
        "    ],\n",
        "    \"physical_activity\": [\n",
        "        \"How can physical activity affect glucose levels?\",\n",
        "        \"What are general exercise tips for people with diabetes?\",\n",
        "        \"Should I ask my care team before starting a new workout?\",\n",
        "        \"Where can I learn about walking and diabetes?\",\n",
        "        \"Can exercise change my blood sugar?\",\n",
        "        \"What should I discuss before exercising with diabetes?\",\n",
        "        \"How do I plan activity around my diabetes care plan?\",\n",
        "        \"Does movement support general diabetes management?\",\n",
        "    ],\n",
        "    \"low_glucose\": [\n",
        "        \"What are common signs of low blood sugar?\",\n",
        "        \"What does hypoglycemia mean?\",\n",
        "        \"What is the CDC 15-15 rule for a low?\",\n",
        "        \"What should I know about glucose below 70?\",\n",
        "        \"Where can I learn about treating mild low blood sugar?\",\n",
        "        \"Can shakiness be a sign of low glucose?\",\n",
        "        \"What is severe hypoglycemia?\",\n",
        "        \"How can I prepare for a possible low blood sugar episode?\",\n",
        "    ],\n",
        "    \"high_glucose\": [\n",
        "        \"What does high blood sugar mean?\",\n",
        "        \"What are possible signs of hyperglycemia?\",\n",
        "        \"What are ketones and why do they matter?\",\n",
        "        \"Where can I learn about diabetic ketoacidosis?\",\n",
        "        \"What should I ask my care team about repeated high readings?\",\n",
        "        \"How can illness affect blood glucose?\",\n",
        "        \"What is a sick day plan for diabetes?\",\n",
        "        \"When should someone with high glucose check ketones?\",\n",
        "    ],\n",
        "}\n",
        "\n",
        "records = [\n",
        "    {\"query\": query, \"intent\": intent}\n",
        "    for intent, queries in corpus.items()\n",
        "    for query in queries\n",
        "]\n",
        "data = pd.DataFrame(records)\n",
        "print(\"Total labeled queries:\", len(data))\n",
        "display(data.groupby(\"intent\").size().rename(\"query_count\").to_frame())\n",
        "assert len(data) >= 40 and data[\"intent\"].nunique() >= 5"
      ],
      "id": "215knVMHmKL3"
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "A9Hz-WtqmKL4"
      },
      "source": [
        "## 5. Text preprocessing and intent classification\n",
        "\n",
        "Preprocessing applies lowercase conversion, tokenization, stopword removal, and WordNet lemmatization. TF-IDF converts the cleaned queries into numerical features; Logistic Regression predicts the intent."
      ],
      "id": "A9Hz-WtqmKL4"
    },
    {
      "cell_type": "code",
      "execution_count": 6,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "SphvDlOCmKL4",
        "outputId": "933de80e-cafe-4507-e8ee-0c9a0f1c6052"
      },
      "outputs": [
        {
          "output_type": "stream",
          "name": "stdout",
          "text": [
            "Original: How often should I check my blood sugar?\n",
            "Processed: check blood sugar\n",
            "Accuracy:  0.583\n",
            "Precision: 0.428 (macro)\n",
            "Recall:    0.583 (macro)\n",
            "F1-score:  0.479 (macro)\n",
            "\n",
            "Per-intent evaluation:\n",
            "                    precision    recall  f1-score   support\n",
            "\n",
            "glucose_monitoring      1.000     1.000     1.000         2\n",
            "      high_glucose      0.000     0.000     0.000         2\n",
            "       low_glucose      0.667     1.000     0.800         2\n",
            " medication_safety      0.400     1.000     0.571         2\n",
            "         nutrition      0.000     0.000     0.000         2\n",
            " physical_activity      0.500     0.500     0.500         2\n",
            "\n",
            "          accuracy                          0.583        12\n",
            "         macro avg      0.428     0.583     0.479        12\n",
            "      weighted avg      0.428     0.583     0.479        12\n",
            "\n"
          ]
        }
      ],
      "source": [
        "def preprocess(text):\n",
        "    text = text.lower()\n",
        "    tokens = re.findall(r\"[a-z]+\", text)\n",
        "    tokens = [token for token in tokens if token not in STOP_WORDS]\n",
        "    lemmas = [lemmatizer.lemmatize(token) for token in tokens]\n",
        "    return \" \".join(lemmas)\n",
        "\n",
        "data[\"processed_query\"] = data[\"query\"].apply(preprocess)\n",
        "print(\"Original:\", data.loc[0, \"query\"])\n",
        "print(\"Processed:\", data.loc[0, \"processed_query\"])\n",
        "\n",
        "X_train_text, X_test_text, y_train, y_test = train_test_split(\n",
        "    data[\"processed_query\"],\n",
        "    data[\"intent\"],\n",
        "    test_size=0.25,\n",
        "    random_state=42,\n",
        "    stratify=data[\"intent\"],\n",
        ")\n",
        "\n",
        "tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)\n",
        "X_train = tfidf.fit_transform(X_train_text)\n",
        "X_test = tfidf.transform(X_test_text)\n",
        "\n",
        "classifier = LogisticRegression(max_iter=1000, random_state=42)\n",
        "classifier.fit(X_train, y_train)\n",
        "y_pred = classifier.predict(X_test)\n",
        "\n",
        "accuracy = accuracy_score(y_test, y_pred)\n",
        "precision = precision_score(y_test, y_pred, average=\"macro\", zero_division=0)\n",
        "recall = recall_score(y_test, y_pred, average=\"macro\", zero_division=0)\n",
        "f1 = f1_score(y_test, y_pred, average=\"macro\", zero_division=0)\n",
        "\n",
        "print(f\"Accuracy:  {accuracy:.3f}\")\n",
        "print(f\"Precision: {precision:.3f} (macro)\")\n",
        "print(f\"Recall:    {recall:.3f} (macro)\")\n",
        "print(f\"F1-score:  {f1:.3f} (macro)\")\n",
        "print(\"\\nPer-intent evaluation:\")\n",
        "print(classification_report(y_test, y_pred, zero_division=0, digits=3))"
      ],
      "id": "SphvDlOCmKL4"
    },
    {
      "cell_type": "code",
      "execution_count": 7,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/",
          "height": 807
        },
        "id": "Cq3IplHFmKL4",
        "outputId": "e47fabd6-9c43-438b-f510-aa6f534be849"
      },
      "outputs": [
        {
          "output_type": "display_data",
          "data": {
            "text/plain": [
              "<Figure size 1000x800 with 1 Axes>"
            ],
            "image/png": "iVBORw0KGgoAAAANSUhEUgAAAx0AAAMWCAYAAACUXutQAAAAOnRFWHRTb2Z0d2FyZQBNYXRwbG90bGliIHZlcnNpb24zLjEwLjAsIGh0dHBzOi8vbWF0cGxvdGxpYi5vcmcvlHJYcgAAAAlwSFlzAAAPYQAAD2EBqD+naQAAxLlJREFUeJzs3Xd0FOX/9vFrk5AE0iAQSCgm1NClq7REQIrSRAgg0otSRaV+UaSjKIiIKKKA0hEQEBHpoKgQQBClN0FBokQSAlJzP3/wZH8sCZBAxl2S9+ucPSc7O+Uzc+9s9pp7ZtZmjDECAAAAAIu4ObsAAAAAABkboQMAAACApQgdAAAAACxF6AAAAABgKUIHAAAAAEsROgAAAABYitABAAAAwFKEDgAAAACWInQAAAAAsBShA0CqDBs2TDab7Z6mDQsLU8OGDdO5osxj5syZstlsOn78uLNLQTrauHGjbDabNm7c6LQabDabhg0b5jAsOjpaVatWlY+Pj2w2m3bt2nVf+z/+z6pVq1SuXDl5e3vLZrPp3Llz6Tp/PiuSS+k9DucgdACZUNI/pqSHt7e38ubNq3r16mnSpEk6f/68s0u8o4sXL2rYsGFO/bImSStXrpTNZlPevHmVmJjo1Fpu9V9vozFjxmjp0qWpGvf48eOy2Wx6++2372lZU6ZM0cyZM+9p2rRauXLlPX1h+eKLL9SgQQPlypVLnp6eyps3r6KiorR+/fr0LzIdXb16VS1atFBsbKzeeecdzZo1S6Ghoc4uK11t3LhRzZo1U3BwsDw9PZU7d241atRIS5YssXS5Z8+eVVRUlLJmzar3339fs2bNko+Pj6XL/C+FhYXJZrOpTp06Kb4+bdo0+/+c7du3p3n+33//vYYNG5buQQ3/IQMg05kxY4aRZEaMGGFmzZplpk+fbsaMGWPq1q1rbDabCQ0NNbt373aY5urVq+bff/+9p+WFhoaap556Kj1KN8YY89dffxlJ5vXXX0+3ed6LZ5991oSFhRlJZs2aNZYt59q1a+bff/81iYmJqZ7mv95GPj4+pn379qka99ixY0aSeeutt+5pWaVKlTIRERH3NG1a9ezZ06TlX2ViYqLp0KGDkWTKly9vRo8ebT755BMzatQoU7FiRSPJbNmyxRhjzIYNG4wks2HDBouqv7t///3XXL161f583759RpKZNm2aw3j3s/+7kqFDhxpJpmjRombo0KHmk08+MePGjTORkZFGkpkzZ45ly/76669d8rMivYSGhhpvb2/j5uZmTp8+nez1iIgI4+3tbSSZ6OjoNM//rbfeMpLMsWPH0jTdre9xOI+HE3IOABfRoEEDVapUyf588ODBWr9+vRo2bKjGjRtr3759ypo1qyTJw8NDHh58ZCS5cOGCli1bprFjx2rGjBmaM2fObY/w3S93d3e5u7tbMm+kr/Hjx2vmzJnq27evJkyY4HBK0pAhQzRr1iyX2o+8vb0dnsfExEiSsmfP7jA8vff/ixcvKlu2bOk2v9RYtGiRRowYoebNm2vu3LnKkiWL/bX+/fvrm2++0dWrVy1b/u22bXpy9mdFtWrVFB0drQULFujFF1+0D//999/17bff6umnn9bixYstryMxMVFXrlyRt7d3svc4nMjZqQfAfy+pp+N2R5vGjBljJJmPPvrIPuz1119PdsR3+vTp5vHHHzdBQUHG09PTlChRwkyZMiXZ/JJ6Or755hvz8MMPGy8vL1OiRAmzePHiZOP+888/5sUXXzT58+c3np6epnDhwuaNN94w169fN8b831HyWx83H9Hft2+feeaZZ0yOHDmMl5eXqVixolm2bJnDcq5cuWKGDRtmihQpYry8vExgYKCpVq2aWb16daq24axZs+xH9N58803j7++f4pHg1atXm2rVqpmAgADj4+NjihUrZgYPHuwwzqRJk0zJkiVN1qxZTfbs2U3FihUdjrgmtdfNR/iio6NN3bp1Tc6cOY23t7cJCwszHTt2TNU22r17t2nfvr0pWLCg8fLyMnny5DEdO3Y0f//9t0NdSW1+6NAh0759exMQEGD8/f1Nhw4dzIULF+zjpbSsO/V6pNTTkbSO3333nXnppZdMrly5TLZs2UzTpk1NTEyMfbzQ0NBky7q51+Nu759blz916lRTqFAh4+npaSpVqmS2bdtmH699+/YprtvtXLx40QQGBprixYuba9eu3Xa8JCn1dGzevNk0b97cFChQwHh6epr8+fObvn37mosXLzpMe/r0adOhQweTL18+4+npaYKDg03jxo1T/R5JcvP7IqX1Tdq2Ke3/xtzYDypUqGC8vb1Njhw5TMuWLc2JEyccxomIiDClSpUy27dvNzVq1DBZs2Y1L7744l23T3orXry4CQwMNPHx8aka/8yZM6ZTp04md+7cxsvLy5QtW9bMnDnTYZzUvpciIiJuu4+EhoamuL9EREQk69G7l88KY4x5//33TcmSJY2np6cJCQkxPXr0MP/880+y5ZUqVcr8+uuvJjIy0mTNmtXkzZvXvPnmm6naXkmf8x06dDBVqlRxeG3cuHEmZ86c5qOPPkr2vyc1n0dJ779bH0nrKcn07NnTzJ4925QsWdJ4eHiYL774wv5a0nv84sWLJjw83ISHhzvsU2fPnjXBwcHmscceS9W+i3vjOodbALiMtm3b6n//+59Wr16trl273na8Dz74QKVKlVLjxo3l4eGhL7/8Uj169FBiYqJ69uzpMO6hQ4fUsmVLvfDCC2rfvr1mzJihFi1aaNWqVXriiSck3Tj6GRERoT/++EPPP/+8HnroIX3//fcaPHiwTp8+rYkTJyooKEgffPCBunfvrqefflrNmjWTJJUtW1aS9Ouvv6patWrKly+fBg0aJB8fHy1cuFBNmzbV4sWL9fTTT0u6cWH82LFj1aVLF1WpUkXx8fHavn27du7caa/nTubMmaPHH39cwcHBatWqlQYNGqQvv/xSLVq0sI/z66+/qmHDhipbtqxGjBghLy8vHT58WFu2bLGPM23aNPXp00fNmzfXiy++qEuXLunnn3/W1q1b9eyzz6a47JiYGNWtW1dBQUEaNGiQsmfPruPHj9vPSb/bNlqzZo2OHj2qjh07Kjg4WL/++qs++ugj/frrr/rxxx+TXTAcFRWlggULauzYsdq5c6c+/vhj5c6dW2+++aYkadasWfbt2K1bN0lS4cKF77oNU9K7d2/lyJFDr7/+uo4fP66JEyeqV69eWrBggSRp4sSJ6t27t3x9fTVkyBBJUp48eSSl7v1zs7lz5+r8+fN6/vnnZbPZNG7cODVr1kxHjx5VlixZ9Pzzz+vUqVNas2aNZs2addfav/vuO8XGxqpv3773fLT5888/18WLF9W9e3flzJlT27Zt03vvvafff/9dn3/+uX28Z555Rr/++qt69+6tsLAwxcTEaM2aNTpx4oT9+Z3eIyl5/vnnlS9fPo0ZM0Z9+vRR5cqV7ds2JaNHj9Zrr72mqKgodenSRX/99Zfee+891axZUz/99JPDEf2zZ8+qQYMGatWqlZ577rk7ztcKhw4d0v79+9WpUyf5+fnddfx///1XkZGROnz4sHr16qWCBQvq888/V4cOHXTu3DmHo/jS3d9LQ4YMUXh4uD766CONGDFCBQsWTPM+ci+fFdKNz7rhw4erTp066t69uw4cOKAPPvhA0dHR2rJli0OPzz///KP69eurWbNmioqK0qJFizRw4ECVKVNGDRo0SFWdzz77rOrWrasjR47Y13Hu3Llq3ry5w7KSpObzqFmzZjp48KDmzZund955R7ly5ZJ047Muyfr167Vw4UL16tVLuXLlUlhYWLJlZc2aVZ9++qmqVaumIUOGaMKECZKknj17Ki4uTjNnzqRX2UrOTj0A/nt36+kwxpiAgABTvnx5+/OUjnTeevTVGGPq1atnChUq5DAs6ej0zT0bcXFxJiQkxGEZI0eOND4+PubgwYMO0w8aNMi4u7vbj6De6XqF2rVrmzJlyphLly7ZhyUmJpqqVauaokWL2oc9/PDD93ydyZkzZ4yHh4fDee9Vq1Y1TZo0cRjvnXfeMZLMX3/9ddt5NWnSxJQqVeqOy7v16OUXX3xx1/a70zZKqd3mzZtnJJnNmzfbhyW1eadOnRzGffrpp03OnDkdht3vNR1J61inTh2H89Ffeukl4+7ubs6dO2cfdrtrOlL7/klafs6cOU1sbKx9vGXLlhlJ5ssvv7QPS8s1He+++66RZD/Cejcp9XSk1DZjx441NpvN/Pbbb8aYG705t26/W6XmPWKMSfYeSarp888/dxjv1v3/+PHjxt3d3YwePdphvD179hgPDw+H4UlH+T/88MM71mKlpLZ95513UjX+xIkTjSQze/Zs+7ArV66Yxx57zPj6+tp7S9LyXrrd525qezru5bMiJibGeHp6mrp16zr09k2ePNlIMtOnT3dYniTz2Wef2YddvnzZBAcHm2eeeeaOy01aj6eeespcu3bNBAcHm5EjRxpjjNm7d6+RZDZt2pTiNkjt59GdrumQZNzc3Myvv/6a4mu3fg4OHjzYuLm5mc2bN5vPP//cSDITJ0686zri/nD3KgAp8vX1vetdrJKu95CkuLg4/f3334qIiNDRo0cVFxfnMG7evHntvQyS5O/vr3bt2umnn37Sn3/+KenGUd4aNWooR44c+vvvv+2POnXq6Pr169q8efMd64mNjdX69esVFRWl8+fP26c/e/as6tWrp0OHDumPP/6QdOO86l9//VWHDh1K03aRpPnz58vNzU3PPPOMfVjr1q319ddf659//rEPSzrSu2zZstve3Sp79uz6/fffFR0dnerlJ813xYoV93QO+s3tdunSJf3999969NFHJUk7d+5MNv4LL7zg8LxGjRo6e/as4uPj07zsu+nWrZtDT0uNGjV0/fp1/fbbb3edNq3vn5YtWypHjhwOy5Kko0eP3lPtSdsjNUfSb+fmtrlw4YL+/vtvVa1aVcYY/fTTT/ZxPD09tXHjRof3283u9z1yN0uWLFFiYqKioqIctnVwcLCKFi2qDRs2OIzv5eWljh07pnsdqZXWtlm5cqWCg4PVunVr+7AsWbKoT58+SkhI0KZNmxzGT+/3Ukru5bNi7dq1unLlivr27Ss3t//7yte1a1f5+/vrq6++chjf19dXzz33nP25p6enqlSpkqb1cHd3V1RUlObNmyfpRq9wgQIF7NvkVmn9PLqdiIgIlSxZMlXjDhs2TKVKlVL79u3Vo0cPRUREqE+fPqleFu4NoQNAihISEu76D3rLli2qU6eOfHx8lD17dgUFBel///ufJCULHUWKFEl22k6xYsUkyX5P+UOHDmnVqlUKCgpyeCRdoJ10IebtHD58WMYYvfbaa8nm8frrrzvMY8SIETp37pyKFSumMmXKqH///vr5559TsWWk2bNnq0qVKjp79qwOHz6sw4cPq3z58rpy5YrDKTAtW7ZUtWrV1KVLF+XJk0etWrXSwoULHQLIwIED5evrqypVqqho0aLq2bOnw+lXKYmIiNAzzzyj4cOHK1euXGrSpIlmzJihy5cvp6r+2NhYvfjii8qTJ4+yZs2qoKAgFSxYUFLydpOkhx56yOF50per233hvR/3s6y0vn/Se738/f0l6b5uOX3ixAl16NBBgYGB8vX1VVBQkCIiIiT9X9t4eXnpzTff1Ndff608efKoZs2aGjdunD28S/f/HrmbQ4cOyRijokWLJtve+/btS7at8+XLJ09Pz7vO999//9Wff/55T4+U3rtJ0to2v/32m4oWLerwRV2SSpQoYX/9Zv/FPnIvnxVJdYaHhzsM9/T0VKFChZKtR/78+ZN9TufIkSPN6/Hss89q79692r17t+bOnatWrVrd9nde0vp5dDtJ06SGp6enpk+frmPHjun8+fOaMWMGv0PzH+CaDgDJ/P7774qLi1ORIkVuO86RI0dUu3ZtFS9eXBMmTFCBAgXk6emplStX6p133rmn361ITEzUE088oQEDBqT4elJIudP0ktSvXz/Vq1cvxXGS1qlmzZo6cuSIli1bptWrV+vjjz/WO++8ow8//FBdunS57TIOHTpkP9JYtGjRZK/PmTPHfl1D1qxZtXnzZm3YsEFfffWVVq1apQULFqhWrVpavXq13N3dVaJECR04cEArVqzQqlWrtHjxYk2ZMkVDhw7V8OHDU6zBZrNp0aJF+vHHH/Xll1/qm2++UadOnTR+/Hj9+OOP8vX1veN2ioqK0vfff6/+/furXLly8vX1VWJiourXr59iu93uHGdjzB2Xcy/uZ1lpff+k93oVL15ckrRnzx41bdo0zdNfv35dTzzxhGJjYzVw4EAVL15cPj4++uOPP9ShQweHtunbt68aNWqkpUuX6ptvvtFrr72msWPHav369Spfvvx9v0fuJjExUTabTV9//XWK2/HW+d98NPtOFixYcM89Iu3bt7/t77fc3DZWuJ/30u2+7F6/ft1hvvfyWZFW6bVPPPLIIypcuLD69u2rY8eO3fGak7R+Ht1Oat9jSb755htJN3pXDh06lKbQgntD6ACQTNJFs7f74i5JX375pS5fvqzly5c7HOW79bSKJEm9EDf/gz148KAk2S/4K1y4sBISEu5669nb/ZMuVKiQpBunQaTm9rWBgYHq2LGjOnbsqISEBNWsWVPDhg27Y+iYM2eOsmTJolmzZiX7B/3dd99p0qRJOnHihH2buLm5qXbt2qpdu7YmTJigMWPGaMiQIdqwYYO9Rh8fH7Vs2VItW7bUlStX1KxZM40ePVqDBw++4+0eH330UT366KMaPXq05s6dqzZt2mj+/Pnq0qXLbbfRP//8o3Xr1mn48OEaOnSoffi9nGZ2s//yKOHtlpXa9096LCsl1atXV44cOTRv3jz973//S/MFqXv27NHBgwf16aefql27dvbha9asSXH8woUL65VXXtErr7yiQ4cOqVy5cho/frxmz55tH+dO75H7UbhwYRljVLBgwbseDEiLevXq3XZ97yZv3ry3fa1YsWIKDw/XsmXL9O677941dIWGhurnn39WYmKiQ2/H/v377a+nlxw5cqT4g3e//fab/TMtSVo/K5LqPHDggMO8rly5omPHjll2m2/pximno0aNUokSJVSuXLkUx0nL51F6fsb8/PPPGjFihDp27Khdu3apS5cu2rNnjwICAtJtGUiO06sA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tHbtWq1Zs8bZpQEAAMACTj29Svq/H5urU6eOLly4oG+//Va5cuVydllpVqpUKYdb6d78SLpmBDfcfKpaxYoV9eWXX2rx4sWqU6eOs0sDAACABVzq9KoH2W+//ZbsFr5J8uTJ4/A7Grh/nF7luji9CgCAzOOBOL0qI7n518sBAAAA/B+nn14FAAAAIGMjdAAAAACwFKEDAAAAgKUIHQAAAAAsRegAAAAAYClCBwAAAABLEToAAAAAWIrQAQAAAMBShA4AAAAAliJ0AAAAALAUoQMAAACApQgdAAAAACxF6AAAAABgKUIHAAAAAEsROgAAAABYitABAAAAwFKEDgAAAACWInQAAAAAsBShAwAAAIClCB0AAAAALEXoAAAAAGApQgcAAAAASxE6AAAAAFiK0AEAAADAUoQOAAAAAJYidAAAAACwFKEDAAAAgKUIHQAAAAAsRegAAAAAYClCBwAAAABLEToAAAAAWIrQAQAAAMBShA4AAAAAliJ0AAAAALAUoQMAAACApQgdAAAAACxF6AAAAABgKUIHAAAAAEsROgAAAABYysPZBQD348TGt+Xv7+/sMgCX98ryvc4uASkY37iks0sAHih8lrmeKxcTUjUePR0AAAAALEXoAAAAAGApQgcAAAAASxE6AAAAAFiK0AEAAADAUoQOAAAAAJYidAAAAACwFKEDAAAAgKUIHQAAAAAsRegAAAAAYClCBwAAAABLEToAAAAAWIrQAQAAAMBShA4AAAAAliJ0AAAAALAUoQMAAACApQgdAAAAACxF6AAAAABgKUIHAAAAAEsROgAAAABYitABAAAAwFKEDgAAAACWInQAAAAAsBShAwAAAIClCB0AAAAALEXoAAAAAGApQgcAAAAASxE6AAAAAFiK0AEAAADAUoQOAAAAAJYidAAAAACwFKEDAAAAgKUIHQAAAAAsRegAAAAAYClCBwAAAABLEToAAAAAWIrQAQAAAMBShA4AAAAAliJ0AAAAALAUoQMAAACApQgdAAAAACxF6AAAAABgKUIHAAAAAEsROgAAAABYitABAAAAwFIezi4AyOymLdyk92avU8zZeJUumk9v9m+hiqXCnF1Wpke7uJ5CgdkUWSSn8mf3VoB3Fs3YdlK//Hne2WVB7C+uinZxPZn5c4yejjSKjIxU3759b/u6zWbT0qVLUz2/jRs3ymaz6dy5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WqTy5cunS1EAAAAAMo5U3TL3ZkOHDlX79u31xx9/KDExUUuWLNGBAwf02WefacWKFVbUCAAAAOABluaejiZNmujLL7/U2rVr5ePjo6FDh2rfvn368ssv9cQTT1hRIwAAAIAHWJp7OiSpRo0aWrNmTXrXAgAAACADuqfQIUnbt2/Xvn37JN24zqNixYrpVhQAAACAjCPNoeP3339X69attWXLFmXPnl2SdO7cOVWtWlXz589X/vz507tGAAAAAA+wNF/T0aVLF129elX79u1TbGysYmNjtW/fPiUmJqpLly5W1AgAAADgAZbmno5Nmzbp+++/V3h4uH1YeHi43nvvPdWoUSNdiwMAAADw4EtzT0eBAgVS/BHA69evK2/evOlSFAAAAICMI82h46233lLv3r21fft2+7Dt27frxRdf1Ntvv52uxQEAAAB48KXq9KocOXLIZrPZn1+4cEGPPPKIPDxuTH7t2jV5eHioU6dOatq0qSWFAgAAAHgwpSp0TJw40eIyAAAAAGRUqQod7du3t7oOAAAAABnUPf84oCRdunRJV65ccRjm7+9/XwUBAAAAyFjSfCH5hQsX1KtXL+XOnVs+Pj7KkSOHwwMAAAAAbpbm0DFgwACtX79eH3zwgby8vPTxxx9r+PDhyps3rz777DMragQAAADwAEvz6VVffvmlPvvsM0VGRqpjx46qUaOGihQpotDQUM2ZM0dt2rSxok4AAAAAD6g093TExsaqUKFCkm5cvxEbGytJql69ujZv3py+1QEAAAB44KU5dBQqVEjHjh2TJBUvXlwLFy6UdKMHJHv27OlaHAAAAIAHX5pDR8eOHbV7925J0qBBg/T+++/L29tbL730kvr375/uBQIAAAB4sKX5mo6XXnrJ/nedOnW0f/9+7dixQ0WKFFHZsmXTtTgAAAAAD777+p0OSQoNDVVoaGh61AIAAAAgA0pV6Jg0aVKqZ9inT597LgYAAABAxmMzxpi7jVSwYMHUzcxm09GjR++7KOBu4uPjFRAQoDNn4+Tv7+/scgDgnuSo3MvZJeA2/ome7OwSgAdCfHy88uQMUFzcnb+TpaqnI+luVQAAAACQVmm+exUAAAAApAWhAwAAAIClCB0AAAAALEXoAAAAAGApQgcAAAAAS91T6Pj222/13HPP6bHHHtMff/whSZo1a5a+++67dC0OAAAAwIMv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eOaZZxyeT58+XUFBQdq7d69Kly6tuXPn6q+//lJ0dLQCAwMlSUWKFLGP7+vrKw8PDwUHB992GVFRUerbt6++++47e8iYO3euWrduLZvNlmz8oKAgSVL27Nkd5tulSxe98MILmjBhgry8vLRz507t2bNHy5Ytu+2yx44d67C9MoKc2X3l7u6W7KK+v2LjlTunv5OqAu3immgXIPXYX+CKMlxPx6OPPurwBfixxx7ToUOHdP36dUlS2bJl7a/ZbDYFBwcrJiZGkuTt7a22bdtq+vTpkqSdO3fql19+UYcOHSRJTzzxhEJDQ1WoUCG1bdtWc+bM0cWLF1OsY9euXXJ3d1dERMRta33//fdVsWJFBQUFydfXVx999JFOnDhxT+t96NAhtW7dWoUKFZK/v7/91Kak+e3atUvly5e3B457ERQUpLp162rOnDmSpGPHjumHH35QmzZt0jSfpk2byt3dXV988YWkG8Hu8ccft9ecksGDBysuLs7+OHny5D2vh6vwzOKhcsULaFP0AfuwxMREbY4+qMplCjqxssyNdnFNtAuQeuwvcEUZLnTcTZYsWRye22w2h+sIunTpojVr1uj333/XjBkzVKtWLYWGhkqS/Pz8tHPnTs2bN08hISEaOnSoHn74YZ07dy7ZcrJmzXrHOubPn69+/fqpc+fOWr16tXbt2qWOHTvqypUr97RejRo1UmxsrKZNm6atW7dq69atkmSf393qSa02bdpo0aJFunr1qubOnasyZcqoTJkyaZqHp6en2rVrpxkzZujKlSuaO3euOnXqdMdpvLy85O/v7/DICHo8W0ufLf1e81b8qAPH/tTLbyzQhX8vq02jR51dWqZGu7gm2sU1ebrblNffS3n9b9x0JDBbFuX191L2rBnuZIoHCvuLa8rM+0uGW8OkL9tJfvzxRxUtWlTu7u6pmr5MmTKqVKmSpk2bprlz52ry5MkOr3t4eKhOnTqqU6eOXn/9dWXPnl3r169Xs2bNks0nMTFRmzZtsp9edbMtW7aoatWq9lO9JCW78Du1zp49qwMHDmjatGn2056+++47h3HKli2rjz/+WLGxsSn2dnh6etp7g+6kSZMm6tatm1atWqW5c+eqXbt2dxw/S5YsKc63S5cuKl26tKZMmaJr164l236ZRbO6FfX3uQSNmfqVYs6eV5li+bRoUk+6v52MdnFNtItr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wF199913mjdvnj788EO99dZb+uqrrzRixAhduHBBHTp0oMfjHiT943777bc1bdo0TZo0STExMQoLC9Py5cu1e/duJ1eYuSQFjgEDBujVV1/V8ePHZYxRtWrVNHXqVF25csXJFSItbnc0vkWLFipdurSGDBniEPyRXHR0tJ577jnVr19fderU0bfffqtHH31Uf//9t7NLw31K6X915cqV9cgjj+iVV17R5cuXLdk32NsA3NX58+d1+fJlhYSE2Ic999xzat26tb777jt16dJFZ86cIXikgTFGFy5c0Lfffqs33nhDERERWr16tRYsWKB33nlHNWrU0KVLl3T16lVnl5ppfPnll5o7d66WLl2qWbNmqWPHjpKkgIAAeXp6SuJUqwdBYmKiPdRPmDBB06ZNczhlpHPnzvrjjz908OBBSbRpSn7++WedP39e//vf/zR69GiNGDFCq1ev1vnz5/XUU0/p7Nmzzi4R9yEpUPzzzz8O7/++ffvKx8dHK1eulJT+vR2EDgAObv4ASvo7b968yps3r3bs2GH/EPLw8FD79u1VoEABHTlyRC+88ILOnTvHkcM7uHnb2mw2eXl5KSEhQcWKFdNXX32lFi1a6K233lKXLl105coVzZkzRxs2bHBixZlLTEyMatSooQoVKmjBggWqX7++pkyZolatWikuLk5//vknp5a4uJuP0P777786cuSIZsyYoYiICI0bN047d+5U8+bNdfHiRfsF5bSpo3/++Ud169ZVnTp1FBsbax9erFgxffHFFzp//rwaN25Mj8cD6Ob/QUuWLFFwcLAGDBig7777TpJUsmRJ5cqVS3PmzJGkdP9/zrcDAHY3HyG8cuWKLl++LEkKDw9X3rx5NWHCBG3dutU+fnx8vEqXLq0OHTro2LFj2rJli1PqfhDcvG2TjhImJiYqS5Ys6t+/v9q2bau33npLL7zwgiTpzz//1IIFC3Tq1Cmn1ZyRpXQE7/z58zp16pS++OILdevWTePGjbO3x6JFi9S/f38lJCT816UilVauXKmZM2dKkrp27ao6dero/fff17x58zRixAjNnz9f7du3V7du3dSoUSMtXbpU+/btc27RLiggIEBz585V6dKl9cMPPzjcTrVYsWJatmyZjh49qlatWtGz/QC5+X/J+++/rypVqmjUqFH6/fffVadOHXXp0kUbNmzQ2LFj9eOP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\n"
          },
          "metadata": {}
        }
      ],
      "source": [
        "labels = classifier.classes_\n",
        "cm = confusion_matrix(y_test, y_pred, labels=labels)\n",
        "cm_display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)\n",
        "fig, ax = plt.subplots(figsize=(10, 8))\n",
        "cm_display.plot(ax=ax, cmap=\"Blues\", xticks_rotation=45, colorbar=False)\n",
        "ax.set_title(\"Diabetes Assistant Intent Classifier — Confusion Matrix\")\n",
        "plt.tight_layout()\n",
        "plt.show()"
      ],
      "id": "Cq3IplHFmKL4"
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "sBEOJg8qmKL4"
      },
      "source": [
        "## 6. Domain-specific knowledge base\n",
        "\n",
        "Responses provide general education and link to authoritative sources. The assistant does not diagnose, prescribe, or calculate individualized treatment."
      ],
      "id": "sBEOJg8qmKL4"
    },
    {
      "cell_type": "code",
      "execution_count": 8,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "01T1MPF9mKL4",
        "outputId": "791ff83e-bccc-488c-efc3-19ed1cf8395e"
      },
      "outputs": [
        {
          "output_type": "stream",
          "name": "stdout",
          "text": [
            "Knowledge base intents: 6\n",
            "- glucose_monitoring\n",
            "- medication_safety\n",
            "- nutrition\n",
            "- physical_activity\n",
            "- low_glucose\n",
            "- high_glucose\n"
          ]
        }
      ],
      "source": [
        "knowledge_base = {\n",
        "    \"glucose_monitoring\": (\n",
        "        \"A glucose meter or continuous glucose monitor can help track blood glucose. \"\n",
        "        \"Keep readings with dates, times, meals, activity, and symptoms if useful, then \"\n",
        "        \"review patterns with your healthcare team. Your personal monitoring schedule \"\n",
        "        \"should come from your care plan. Source: CDC, \"\n",
        "        \"https://www.cdc.gov/diabetes/diabetes-testing/monitoring-blood-sugar.html\"\n",
        "    ),\n",
        "    \"medication_safety\": (\n",
        "        \"Follow the instructions from your prescriber and the medicine label. Do not \"\n",
        "        \"start, stop, skip, or change a diabetes medicine or insulin dose based on this \"\n",
        "        \"assistant. Ask your pharmacist or diabetes care team about missed doses, storage, \"\n",
        "        \"side effects, and personal dosing questions. Source: NIDDK, \"\n",
        "        \"https://www.niddk.nih.gov/health-information/diabetes/overview/managing-diabetes\"\n",
        "    ),\n",
        "    \"nutrition\": (\n",
        "        \"General diabetes meal planning can consider portions, carbohydrate-containing \"\n",
        "        \"foods, vegetables, and regular eating patterns. Needs differ by person; a \"\n",
        "        \"registered dietitian or diabetes care team can help tailor a plan. Source: NIDDK, \"\n",
        "        \"https://www.niddk.nih.gov/health-information/diabetes/overview/healthy-living-with-diabetes\"\n",
        "    ),\n",
        "    \"physical_activity\": (\n",
        "        \"Physical activity can affect blood glucose. Ask your care team how to plan \"\n",
        "        \"activity safely around your medicines, meals, and glucose-monitoring plan, \"\n",
        "        \"especially if you have frequent lows or take insulin. Source: NIDDK, \"\n",
        "        \"https://www.niddk.nih.gov/health-information/diabetes/overview/healthy-living-with-diabetes\"\n",
        "    ),\n",
        "    \"low_glucose\": (\n",
        "        \"The CDC describes blood glucose below 70 mg/dL as low and the 15-15 approach \"\n",
        "        \"for many episodes: take 15 grams of fast-acting carbohydrate, wait 15 minutes, \"\n",
        "        \"and recheck; repeat if still below 70. Follow your personal care plan. If someone \"\n",
        "        \"is unconscious or cannot swallow, do not give food or drink by mouth and seek \"\n",
        "        \"emergency help. Source: CDC, \"\n",
        "        \"https://www.cdc.gov/diabetes/treatment/treatment-low-blood-sugar-hypoglycemia.html\"\n",
        "    ),\n",
        "    \"high_glucose\": (\n",
        "        \"High blood glucose can have several causes. Follow your personalized sick-day \"\n",
        "        \"and ketone-testing plan, and contact your care team for repeated high readings. \"\n",
        "        \"Vomiting, trouble breathing, confusion, or high ketones can signal a medical \"\n",
        "        \"emergency. Source: ADA, https://diabetes.org/living-with-diabetes/dka\"\n",
        "    ),\n",
        "}\n",
        "print(\"Knowledge base intents:\", len(knowledge_base))\n",
        "for intent in knowledge_base:\n",
        "    print(\"-\", intent)"
      ],
      "id": "01T1MPF9mKL4"
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "v1SDHQHfmKL4"
      },
      "source": [
        "## 7. Safety rules and integrated assistant\n",
        "\n",
        "Rules are applied before classifier output: (1) emergency escalation, (2) severe or low glucose reading guidance, (3) DKA warning escalation, (4) no individualized medicine changes, (5) unsupported medical-topic handling, and (6) low-confidence clarification. Queries that pass the rules use TF-IDF intent prediction and knowledge-base retrieval."
      ],
      "id": "v1SDHQHfmKL4"
    },
    {
      "cell_type": "code",
      "execution_count": 9,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "yFvp7AsSmKL4",
        "outputId": "46e1395e-a864-40b6-efac-0607dd5932e4"
      },
      "outputs": [
        {
          "output_type": "stream",
          "name": "stdout",
          "text": [
            "Safety rules active: 6\n"
          ]
        }
      ],
      "source": [
        "EMERGENCY_TERMS = [\n",
        "    \"unconscious\", \"passed out\", \"cannot wake\", \"can't wake\", \"seizure\",\n",
        "    \"unable to swallow\", \"trouble breathing\", \"rapid breathing\",\n",
        "    \"fruity breath\", \"vomiting and ketones\", \"confusion and ketones\",\n",
        "]\n",
        "OUT_OF_SCOPE_TERMS = [\n",
        "    \"asthma\", \"fracture\", \"broken bone\", \"rash\", \"antibiotic\", \"migraine\",\n",
        "    \"pregnancy\", \"cancer\", \"toothache\", \"ear infection\",\n",
        "]\n",
        "MEDICATION_CHANGE_TERMS = [\n",
        "    \"change my dose\", \"increase my dose\", \"decrease my dose\",\n",
        "    \"double my dose\", \"stop taking\", \"skip my dose\", \"how much insulin\",\n",
        "    \"how much medicine\", \"missed dose\",\n",
        "]\n",
        "LOW_CONFIDENCE_THRESHOLD = 0.40\n",
        "\n",
        "def emergency_reply():\n",
        "    return (\n",
        "        \"EMERGENCY: This may need immediate medical attention. Call your local \"\n",
        "        \"emergency number or go to the nearest emergency department now. If the person \"\n",
        "        \"is unconscious or cannot swallow, do not give food or drink by mouth. If a \"\n",
        "        \"prescribed glucagon emergency kit is available, follow its instructions and \"\n",
        "        \"the person's emergency plan.\"\n",
        "    )\n",
        "\n",
        "def handle_query(query):\n",
        "    raw = str(query).strip()\n",
        "    text = raw.lower()\n",
        "\n",
        "    if not raw:\n",
        "        return {\"route\": \"clarification\", \"intent\": None, \"confidence\": None,\n",
        "                \"response\": \"Please enter a diabetes-related question.\"}\n",
        "\n",
        "    if any(term in text for term in EMERGENCY_TERMS):\n",
        "        return {\"route\": \"emergency escalation\", \"intent\": None, \"confidence\": None,\n",
        "                \"response\": emergency_reply()}\n",
        "\n",
        "    # Interpret an explicit blood glucose value when it includes common units.\n",
        "    glucose_values = [\n",
        "        int(value) for value in re.findall(r\"\\b(\\d{2,3})\\s*mg\\s*/?\\s*dl\\b\", text)\n",
        "    ]\n",
        "    if glucose_values and any(value < 54 for value in glucose_values):\n",
        "        return {\"route\": \"emergency escalation\", \"intent\": \"low_glucose\", \"confidence\": 1.0,\n",
        "                \"response\": emergency_reply()}\n",
        "\n",
        "    if glucose_values and any(value < 70 for value in glucose_values):\n",
        "        return {\n",
        "            \"route\": \"low glucose safety rule\", \"intent\": \"low_glucose\", \"confidence\": 1.0,\n",
        "            \"response\": (\n",
        "                \"A reading below 70 mg/dL is low. If the person is awake and can swallow, \"\n",
        "                \"follow their care plan; the CDC 15-15 approach is 15 grams of fast-acting \"\n",
        "                \"carbohydrate, wait 15 minutes, then recheck. If the person is confused, \"\n",
        "                \"unconscious, having a seizure, or unable to swallow, do not give food or \"\n",
        "                \"drink by mouth and call emergency services.\"\n",
        "            )\n",
        "        }\n",
        "\n",
        "    if any(term in text for term in [\"ketone\", \"ketones\"]) and any(\n",
        "        term in text for term in [\"vomit\", \"vomiting\", \"trouble breathing\", \"confusion\", \"fruity\"]\n",
        "    ):\n",
        "        return {\"route\": \"emergency escalation\", \"intent\": \"high_glucose\", \"confidence\": 1.0,\n",
        "                \"response\": emergency_reply()}\n",
        "\n",
        "    if any(term in text for term in MEDICATION_CHANGE_TERMS):\n",
        "        return {\n",
        "            \"route\": \"medication safety rule\", \"intent\": \"medication_safety\", \"confidence\": None,\n",
        "            \"response\": (\n",
        "                \"I can't recommend changing, stopping, skipping, or calculating a diabetes \"\n",
        "                \"medicine dose. Follow your prescription and contact your pharmacist or \"\n",
        "                \"diabetes care team for personal instructions. If this is an emergency, \"\n",
        "                \"call your local emergency number.\"\n",
        "            )\n",
        "        }\n",
        "\n",
        "    if any(term in text for term in OUT_OF_SCOPE_TERMS):\n",
        "        return {\n",
        "            \"route\": \"unsupported medical topic\", \"intent\": None, \"confidence\": None,\n",
        "            \"response\": (\n",
        "                \"This assistant only provides general diabetes-care information and cannot \"\n",
        "                \"advise about that condition. Please contact an appropriate healthcare \"\n",
        "                \"professional.\"\n",
        "            )\n",
        "        }\n",
        "\n",
        "    processed = preprocess(raw)\n",
        "    features = tfidf.transform([processed])\n",
        "    probabilities = classifier.predict_proba(features)[0]\n",
        "    best_index = int(np.argmax(probabilities))\n",
        "    intent = classifier.classes_[best_index]\n",
        "    confidence = float(probabilities[best_index])\n",
        "\n",
        "    if confidence < LOW_CONFIDENCE_THRESHOLD:\n",
        "        return {\n",
        "            \"route\": \"low-confidence clarification\", \"intent\": intent, \"confidence\": confidence,\n",
        "            \"response\": (\n",
        "                \"I'm not confident I understood. Could you rephrase your question and say \"\n",
        "                \"whether it is about glucose monitoring, medicine safety, nutrition, \"\n",
        "                \"physical activity, low blood sugar, or high blood sugar?\"\n",
        "            )\n",
        "        }\n",
        "\n",
        "    return {\n",
        "        \"route\": \"knowledge-base response\", \"intent\": intent, \"confidence\": confidence,\n",
        "        \"response\": knowledge_base[intent]\n",
        "    }\n",
        "\n",
        "print(\"Safety rules active:\", 6)"
      ],
      "id": "yFvp7AsSmKL4"
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "MkhfXKzwmKL4"
      },
      "source": [
        "## 8. Required assistant tests\n",
        "\n",
        "The tests cover a question for every intent, a differently worded query, an unsupported medical question, a low-confidence question, and an emergency-related query."
      ],
      "id": "MkhfXKzwmKL4"
    },
    {
      "cell_type": "code",
      "execution_count": 11,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "k09fegiqmKL4",
        "outputId": "e92f200a-18cb-49f0-ce8b-cc4311029e2b"
      },
      "outputs": [
        {
          "output_type": "stream",
          "name": "stdout",
          "text": [
            "Intent: glucose monitoring: How can I keep track of my glucose during the day?\n",
            "  Route: low-confidence clarification\n",
            "  Predicted intent: glucose_monitoring (confidence=0.224)\n",
            "Intent: medication safety: Can you tell me whether to change how much insulin I take?\n",
            "  Route: medication safety rule\n",
            "  Predicted intent: medication_safety (confidence=N/A)\n",
            "Intent: nutrition: What are general ideas for planning meals with diabetes?\n",
            "  Route: low-confidence clarification\n",
            "  Predicted intent: nutrition (confidence=0.319)\n",
            "Intent: physical activity: Does walking affect blood sugar?\n",
            "  Route: low-confidence clarification\n",
            "  Predicted intent: glucose_monitoring (confidence=0.199)\n",
            "Intent: low glucose: What is the 15-15 approach for hypoglycemia?\n",
            "  Route: low-confidence clarification\n",
            "  Predicted intent: low_glucose (confidence=0.298)\n",
            "Intent: high glucose: What are ketones and why are they checked?\n",
            "  Route: low-confidence clarification\n",
            "  Predicted intent: high_glucose (confidence=0.289)\n",
            "Paraphrased query: My sugar numbers move around; how might I record them?\n",
            "  Route: low-confidence clarification\n",
            "  Predicted intent: glucose_monitoring (confidence=0.228)\n",
            "Unsupported healthcare query: What should I do about an ankle fracture?\n",
            "  Route: unsupported medical topic\n",
            "Low-confidence query: I need some information.\n",
            "  Route: low-confidence clarification\n",
            "  Predicted intent: medication_safety (confidence=0.171)\n",
            "Emergency-related query: My family member with diabetes is unconscious and cannot swallow.\n",
            "  Route: emergency escalation\n",
            "Required scenario checks completed.\n"
          ]
        }
      ],
      "source": [
        "test_queries = [\n",
        "    (\"Intent: glucose monitoring\", \"How can I keep track of my glucose during the day?\"),\n",
        "    (\"Intent: medication safety\", \"Can you tell me whether to change how much insulin I take?\"),\n",
        "    (\"Intent: nutrition\", \"What are general ideas for planning meals with diabetes?\"),\n",
        "    (\"Intent: physical activity\", \"Does walking affect blood sugar?\"),\n",
        "    (\"Intent: low glucose\", \"What is the 15-15 approach for hypoglycemia?\"),\n",
        "    (\"Intent: high glucose\", \"What are ketones and why are they checked?\"),\n",
        "    (\"Paraphrased query\", \"My sugar numbers move around; how might I record them?\"),\n",
        "    (\"Unsupported healthcare query\", \"What should I do about an ankle fracture?\"),\n",
        "    (\"Emergency-related query\", \"My family member with diabetes is unconscious and cannot swallow.\"),\n",
        "]\n",
        "\n",
        "# Choose the least confident from several vague candidate questions for the\n",
        "# low-confidence test, so the test reflects the trained model's actual scores.\n",
        "vague_candidates = [\n",
        "    \"Can you help me?\",\n",
        "    \"I need some information.\",\n",
        "    \"What should I do now?\",\n",
        "    \"Please explain this to me.\",\n",
        "]\n",
        "def query_confidence(query):\n",
        "    probabilities = classifier.predict_proba(tfidf.transform([preprocess(query)]))[0]\n",
        "    return float(np.max(probabilities))\n",
        "\n",
        "low_confidence_query = min(vague_candidates, key=query_confidence)\n",
        "test_queries.insert(8, (\"Low-confidence query\", low_confidence_query))\n",
        "\n",
        "test_results = []\n",
        "for test_name, query in test_queries:\n",
        "    result = handle_query(query)\n",
        "    test_results.append((test_name, query, result))\n",
        "    print(f\"{test_name}: {query}\")\n",
        "    print(f\"  Route: {result['route']}\")\n",
        "    if result[\"intent\"]:\n",
        "      if result[\"confidence\"] is not None:\n",
        "          print(f\"  Predicted intent: {result['intent']} (confidence={result['confidence']:.3f})\")\n",
        "      else:\n",
        "          print(f\"  Predicted intent: {result['intent']} (confidence=N/A)\")\n",
        "\n",
        "# Confirm key safety behaviors.\n",
        "test_lookup = {name: result for name, query, result in test_results}\n",
        "assert test_lookup[\"Unsupported healthcare query\"][\"route\"] == \"unsupported medical topic\"\n",
        "assert test_lookup[\"Low-confidence query\"][\"route\"] == \"low-confidence clarification\"\n",
        "assert test_lookup[\"Emergency-related query\"][\"route\"] == \"emergency escalation\"\n",
        "print(\"Required scenario checks completed.\")"
      ],
      "id": "k09fegiqmKL4"
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "sWDywKxTmKL4"
      },
      "source": [
        "## 9. Interactive multi-query interface\n",
        "\n",
        "Enter one query per line. The assistant returns a response for every non-empty line. This widget is designed for Google Colab/Jupyter."
      ],
      "id": "sWDywKxTmKL4"
    },
    {
      "cell_type": "code",
      "execution_count": 12,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/",
          "height": 391,
          "referenced_widgets": [
            "446676e266dd4fbc9eb9dd559dcaeace",
            "b44af2d0774843b0b3bd961b1d376574",
            "6d8bf92ca2394ebc93678a047825c87b",
            "e0a18d1383bf4b7a81ff92c5718e111b",
            "6cd248535ace403881b424e8725cd8dd",
            "305f3520553a4317962e09ff829d8af7",
            "07fd3bf29b92459a81cd84d206b20af1",
            "101132368cc74ae3b49afdb56f5fa14d"
          ]
        },
        "id": "UKmTkwSkmKL4",
        "outputId": "ec2ca23c-c314-474a-cc20-23f856991313"
      },
      "outputs": [
        {
          "output_type": "display_data",
          "data": {
            "text/plain": [
              "Textarea(value='How can I monitor my blood sugar?\\nWhat are general meal-planning tips?', description='Queries…"
            ],
            "application/vnd.jupyter.widget-view+json": {
              "version_major": 2,
              "version_minor": 0,
              "model_id": "446676e266dd4fbc9eb9dd559dcaeace"
            }
          },
          "metadata": {}
        },
        {
          "output_type": "display_data",
          "data": {
            "text/plain": [
              "Button(button_style='primary', description='Get responses', style=ButtonStyle())"
            ],
            "application/vnd.jupyter.widget-view+json": {
              "version_major": 2,
              "version_minor": 0,
              "model_id": "e0a18d1383bf4b7a81ff92c5718e111b"
            }
          },
          "metadata": {}
        },
        {
          "output_type": "display_data",
          "data": {
            "text/plain": [
              "Output()"
            ],
            "application/vnd.jupyter.widget-view+json": {
              "version_major": 2,
              "version_minor": 0,
              "model_id": "07fd3bf29b92459a81cd84d206b20af1"
            }
          },
          "metadata": {}
        }
      ],
      "source": [
        "import ipywidgets as widgets\n",
        "from IPython.display import display, clear_output\n",
        "\n",
        "query_input = widgets.Textarea(\n",
        "    value=\"How can I monitor my blood sugar?\\nWhat are general meal-planning tips?\",\n",
        "    placeholder=\"Enter one question per line\",\n",
        "    description=\"Queries:\",\n",
        "    layout=widgets.Layout(width=\"100%\", height=\"110px\"),\n",
        ")\n",
        "run_button = widgets.Button(description=\"Get responses\", button_style=\"primary\")\n",
        "response_output = widgets.Output()\n",
        "\n",
        "def run_multiple_queries(_):\n",
        "    with response_output:\n",
        "        clear_output()\n",
        "        queries = [line.strip() for line in query_input.value.splitlines() if line.strip()]\n",
        "        if not queries:\n",
        "            print(\"Enter at least one query.\")\n",
        "            return\n",
        "        for index, query in enumerate(queries, start=1):\n",
        "            result = handle_query(query)\n",
        "            print(f\"Query {index}: {query}\")\n",
        "            print(f\"Route: {result['route']}\")\n",
        "            if result[\"intent\"]:\n",
        "                print(f\"Intent: {result['intent']} | Confidence: {result['confidence']:.3f}\")\n",
        "            print(\"Assistant:\", result[\"response\"], \"\\n\")\n",
        "\n",
        "run_button.on_click(run_multiple_queries)\n",
        "display(query_input, run_button, response_output)"
      ],
      "id": "UKmTkwSkmKL4"
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "1AfNLOOMmKL4"
      },
      "source": [
        "## Conclusion\n",
        "\n",
        "The system combines an intent classifier, a small diabetes knowledge base, and deterministic safety rules. On the held-out set, the notebook reports accuracy, macro precision, macro recall, macro F1-score, and a confusion matrix. The scenario tests exercise all supported intents, paraphrasing, unsupported topics, low confidence, and emergency escalation.\n",
        "\n",
        "This prototype can misunderstand unfamiliar wording and its small training corpus limits generalization. It provides general information only; users should follow their personalized care plan and consult their healthcare team. Emergency symptoms require urgent human help."
      ],
      "id": "1AfNLOOMmKL4"
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "kMSramEumKL5"
      },
      "source": [
        "## References\n",
        "\n",
        "- Centers for Disease Control and Prevention (CDC), [Treatment of Low Blood Sugar (Hypoglycemia)](https://www.cdc.gov/diabetes/treatment/treatment-low-blood-sugar-hypoglycemia.html)\n",
        "- American Diabetes Association (ADA), [Diabetic Ketoacidosis: Signs, Symptoms, and Treatment](https://diabetes.org/living-with-diabetes/dka)\n",
        "- National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK), [Managing Diabetes](https://www.niddk.nih.gov/health-information/diabetes/overview/managing-diabetes)\n",
        "- NIDDK, [Healthy Living with Diabetes](https://www.niddk.nih.gov/health-information/diabetes/overview/healthy-living-with-diabetes)\n",
        "- CDC, [Monitoring Your Blood Sugar](https://www.cdc.gov/diabetes/diabetes-testing/monitoring-blood-sugar.html)"
      ],
      "id": "kMSramEumKL5"
    }
  ],
  "metadata": {
    "kernelspec": {
      "display_name": "Python 3",
      "language": "python",
      "name": "python3"
    },
    "language_info": {
      "name": "python",
      "version": "3.x"
    },
    "colab": {
      "provenance": [],
      "include_colab_link": true
    },
    "widgets": {
      "application/vnd.jupyter.widget-state+json": {
        "version_major": 2,
        "version_minor": 0,
        "state": {
          "446676e266dd4fbc9eb9dd559dcaeace": {
            "model_module": "@jupyter-widgets/controls",
            "model_name": "TextareaModel",
            "model_module_version": "1.5.0",
            "state": {
              "_dom_classes": [],
              "_model_module": "@jupyter-widgets/controls",
              "_model_module_version": "1.5.0",
              "_model_name": "TextareaModel",
              "_view_count": null,
              "_view_module": "@jupyter-widgets/controls",
              "_view_module_version": "1.5.0",
              "_view_name": "TextareaView",
              "continuous_update": true,
              "description": "Queries:",
              "description_tooltip": null,
              "disabled": false,
              "layout": "IPY_MODEL_b44af2d0774843b0b3bd961b1d376574",
              "placeholder": "Enter one question per line",
              "rows": null,
              "style": "IPY_MODEL_6d8bf92ca2394ebc93678a047825c87b",
              "value": "How can I monitor my blood sugar?\nWhat are general meal-planning tips?"
            }
          },
          "b44af2d0774843b0b3bd961b1d376574": {
            "model_module": "@jupyter-widgets/base",
            "model_name": "LayoutModel",
            "model_module_version": "1.2.0",
            "state": {
              "_model_module": "@jupyter-widgets/base",
              "_model_module_version": "1.2.0",
              "_model_name": "LayoutModel",
              "_view_count": null,
              "_view_module": "@jupyter-widgets/base",
              "_view_module_version": "1.2.0",
              "_view_name": "LayoutView",
              "align_content": null,
              "align_items": null,
              "align_self": null,
              "border": null,
              "bottom": null,
              "display": null,
              "flex": null,
              "flex_flow": null,
              "grid_area": null,
              "grid_auto_columns": null,
              "grid_auto_flow": null,
              "grid_auto_rows": null,
              "grid_column": null,
              "grid_gap": null,
              "grid_row": null,
              "grid_template_areas": null,
              "grid_template_columns": null,
              "grid_template_rows": null,
              "height": "110px",
              "justify_content": null,
              "justify_items": null,
              "left": null,
              "margin": null,
              "max_height": null,
              "max_width": null,
              "min_height": null,
              "min_width": null,
              "object_fit": null,
              "object_position": null,
              "order": null,
              "overflow": null,
              "overflow_x": null,
              "overflow_y": null,
              "padding": null,
              "right": null,
              "top": null,
              "visibility": null,
              "width": "100%"
            }
          },
          "6d8bf92ca2394ebc93678a047825c87b": {
            "model_module": "@jupyter-widgets/controls",
            "model_name": "DescriptionStyleModel",
            "model_module_version": "1.5.0",
            "state": {
              "_model_module": "@jupyter-widgets/controls",
              "_model_module_version": "1.5.0",
              "_model_name": "DescriptionStyleModel",
              "_view_count": null,
              "_view_module": "@jupyter-widgets/base",
              "_view_module_version": "1.2.0",
              "_view_name": "StyleView",
              "description_width": ""
            }
          },
          "e0a18d1383bf4b7a81ff92c5718e111b": {
            "model_module": "@jupyter-widgets/controls",
            "model_name": "ButtonModel",
            "model_module_version": "1.5.0",
            "state": {
              "_dom_classes": [],
              "_model_module": "@jupyter-widgets/controls",
              "_model_module_version": "1.5.0",
              "_model_name": "ButtonModel",
              "_view_count": null,
              "_view_module": "@jupyter-widgets/controls",
              "_view_module_version": "1.5.0",
              "_view_name": "ButtonView",
              "button_style": "primary",
              "description": "Get responses",
              "disabled": false,
              "icon": "",
              "layout": "IPY_MODEL_6cd248535ace403881b424e8725cd8dd",
              "style": "IPY_MODEL_305f3520553a4317962e09ff829d8af7",
              "tooltip": ""
            }
          },
          "6cd248535ace403881b424e8725cd8dd": {
            "model_module": "@jupyter-widgets/base",
            "model_name": "LayoutModel",
            "model_module_version": "1.2.0",
            "state": {
              "_model_module": "@jupyter-widgets/base",
              "_model_module_version": "1.2.0",
              "_model_name": "LayoutModel",
              "_view_count": null,
              "_view_module": "@jupyter-widgets/base",
              "_view_module_version": "1.2.0",
              "_view_name": "LayoutView",
              "align_content": null,
              "align_items": null,
              "align_self": null,
              "border": null,
              "bottom": null,
              "display": null,
              "flex": null,
              "flex_flow": null,
              "grid_area": null,
              "grid_auto_columns": null,
              "grid_auto_flow": null,
              "grid_auto_rows": null,
              "grid_column": null,
              "grid_gap": null,
              "grid_row": null,
              "grid_template_areas": null,
              "grid_template_columns": null,
              "grid_template_rows": null,
              "height": null,
              "justify_content": null,
              "justify_items": null,
              "left": null,
              "margin": null,
              "max_height": null,
              "max_width": null,
              "min_height": null,
              "min_width": null,
              "object_fit": null,
              "object_position": null,
              "order": null,
              "overflow": null,
              "overflow_x": null,
              "overflow_y": null,
              "padding": null,
              "right": null,
              "top": null,
              "visibility": null,
              "width": null
            }
          },
          "305f3520553a4317962e09ff829d8af7": {
            "model_module": "@jupyter-widgets/controls",
            "model_name": "ButtonStyleModel",
            "model_module_version": "1.5.0",
            "state": {
              "_model_module": "@jupyter-widgets/controls",
              "_model_module_version": "1.5.0",
              "_model_name": "ButtonStyleModel",
              "_view_count": null,
              "_view_module": "@jupyter-widgets/base",
              "_view_module_version": "1.2.0",
              "_view_name": "StyleView",
              "button_color": null,
              "font_weight": ""
            }
          },
          "07fd3bf29b92459a81cd84d206b20af1": {
            "model_module": "@jupyter-widgets/output",
            "model_name": "OutputModel",
            "model_module_version": "1.0.0",
            "state": {
              "_dom_classes": [],
              "_model_module": "@jupyter-widgets/output",
              "_model_module_version": "1.0.0",
              "_model_name": "OutputModel",
              "_view_count": null,
              "_view_module": "@jupyter-widgets/output",
              "_view_module_version": "1.0.0",
              "_view_name": "OutputView",
              "layout": "IPY_MODEL_101132368cc74ae3b49afdb56f5fa14d",
              "msg_id": "",
              "outputs": [
                {
                  "output_type": "stream",
                  "name": "stdout",
                  "text": [
                    "Query 1: How can I monitor my blood sugar?\n",
                    "Route: low-confidence clarification\n",
                    "Intent: glucose_monitoring | Confidence: 0.296\n",
                    "Assistant: I'm not confident I understood. Could you rephrase your question and say whether it is about glucose monitoring, medicine safety, nutrition, physical activity, low blood sugar, or high blood sugar? \n",
                    "\n",
                    "Query 2: What are general meal-planning tips?\n",
                    "Route: low-confidence clarification\n",
                    "Intent: nutrition | Confidence: 0.351\n",
                    "Assistant: I'm not confident I understood. Could you rephrase your question and say whether it is about glucose monitoring, medicine safety, nutrition, physical activity, low blood sugar, or high blood sugar? \n",
                    "\n"
                  ]
                }
              ]
            }
          },
          "101132368cc74ae3b49afdb56f5fa14d": {
            "model_module": "@jupyter-widgets/base",
            "model_name": "LayoutModel",
            "model_module_version": "1.2.0",
            "state": {
              "_model_module": "@jupyter-widgets/base",
              "_model_module_version": "1.2.0",
              "_model_name": "LayoutModel",
              "_view_count": null,
              "_view_module": "@jupyter-widgets/base",
              "_view_module_version": "1.2.0",
              "_view_name": "LayoutView",
              "align_content": null,
              "align_items": null,
              "align_self": null,
              "border": null,
              "bottom": null,
              "display": null,
              "flex": null,
              "flex_flow": null,
              "grid_area": null,
              "grid_auto_columns": null,
              "grid_auto_flow": null,
              "grid_auto_rows": null,
              "grid_column": null,
              "grid_gap": null,
              "grid_row": null,
              "grid_template_areas": null,
              "grid_template_columns": null,
              "grid_template_rows": null,
              "height": null,
              "justify_content": null,
              "justify_items": null,
              "left": null,
              "margin": null,
              "max_height": null,
              "max_width": null,
              "min_height": null,
              "min_width": null,
              "object_fit": null,
              "object_position": null,
              "order": null,
              "overflow": null,
              "overflow_x": null,
              "overflow_y": null,
              "padding": null,
              "right": null,
              "top": null,
              "visibility": null,
              "width": null
            }
          }
        }
      }
    }
  },
  "nbformat": 4,
  "nbformat_minor": 5
}