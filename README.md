# CMPE_401_Final-Project

## 📊 Dataset & Reproduction Guide

### Dataset Overview
This project uses Gerry (`gpiosenka`)'s **US License Plates - Image Classification** dataset from Kaggle, specifically the deduplicated `new plates` release covering **56 classes** across all 50 US states, Washington, D.C., and 5 US territories (Puerto Rico, Guam, US Virgin Islands, American Samoa, and CNMI; Wake Island is excluded). Key characteristics of the dataset include:

- **Image Format & Framing:** Original `.jpg` images sized at `128 x 224 x 3` (no synthetic augmentation in the source set), cropped so the license plate fills at least ~90% of the frame.
- **Directory Structure:** Organized into split folders (`train`, `valid`/validation, and `test`) with class subfolders inside each split, plus a CSV file for custom split generation.
- **Project Preprocessing & Streams:** In `PlateDetection_401.ipynb`, the pipeline loads the dataset into generator/split workflows for clean plate classification (Stream A), applies heavy Gaussian blur (e.g., kernels 7, 11, 15) for robustness testing (Stream B), and evaluates reinforcement learning contextual bandits (Stream C).

### How to Reproduce
1. **Download the Dataset:** Download the dataset archive (`plates.zip`) from [Kaggle — US License Plates Image Classification](https://www.kaggle.com/datasets/gpiosenka/us-license-plates-image-classification/data).
2. **Upload to Google Drive:** Place `plates.zip` in your Google Drive at:
   ```text
   MyDrive/CMPE_401 Final Project/plates.zip
3. **Download Colab Notebook:** Download the file named "PlateDetection_401.ipynb" and run all steps as needed to reproduce models and upload test images to see the model in action. 

## Background & Inspiration

I have always been fascinated by the sheer variety of license plate designs and how dramatically they change from one state or region to the next. Unlike standardized road signs, license plates act like miniature canvases—packing distinctive color gradients, typography, graphic emblems, and layout bands into a small rectangle.

That fascination really clicked while playing **GeoGuessr**—a geography game that drops you into a random **Google Street View** location and challenges you to figure out where you are in the world using whatever visual clues you can spot around you. One of the most useful clues on the road is the license plates on nearby cars. The catch is that Google Street View automatically blurs out license plates for privacy, leaving behind only a smudged, low-detail patch of color. Yet if you know regional plate designs well enough, even a 2-to-4-color blur and its general layout (like a dark top banner over a warm sunset gradient, or a distinct horizontal stripe) is often enough to narrow down where that plate comes from.

<img width="1376" height="768" alt="image" src="https://github.com/user-attachments/assets/6aff8b86-ec02-4aca-bea0-5c965a6d6aa6" />


That exact "human pattern-recognition under heavy blur" problem inspired this project: can a computer vision model learn to recognize a plate's origin the same way—by picking up on macro color palettes, regional layouts, and design structures even when text details are completely wiped out?

add custom image
add custom banner
name the project to something like Plate detector etc...
Add diagram of architecture 
Add some background info and use cases 

Disclose how origianlly had 80% chance of random blur and val/test was in the 10-20% accruacy 
Then went to 99% blur and improved a lot - got to 49train, 47val and 48test acc.

## 🎯 Project Goals & Scope

* **Baseline Visual Design Recognition (vs. OCR):** Train baseline and iterative neural networks to recognize visual plate characteristics—such as colors, layouts, graphics, and regional design motifs—rather than relying on character-level OCR to transcribe plate text.
* **Real-World Degradation & Low-Information Stress Testing:** Simulate challenging, low-signal imaging conditions—including heavy blur, low resolution, camera motion/shake, and privacy-style censorship—to test how well models preserve state-level visual cues when fine details are lost.
* **Comparison Against Existing Architectures:** Benchmark custom models against established vision architectures (such as ResNet, EfficientNet, and classification backbones like YOLO) to evaluate trade-offs in accuracy, parameter efficiency, and robustness on a niche, high-intra-class-variance plate dataset.

> **Disclaimer:** This project is **not** about reading or decoding license plate numbers/characters. Its goal is strictly to identify **where a plate originates** (the issuing state/jurisdiction) based on visual design features. In many cases getting a clear enough image of a plate while passing by or far away is already hard enough, and we are often only left with a faint blur of the plate itself.

## 📊 Project Architecture & Pipeline
```mermaid
flowchart TD
    %% Global Styling
    classDef data fill:#E8F5E9,stroke:#2E7D32,stroke-width:2px,color:#000;
    classDef clean fill:#E3F2FD,stroke:#1565C0,stroke-width:2px,color:#000;
    classDef blur fill:#FFF3E0,stroke:#EF6C00,stroke-width:2px,color:#000;
    classDef rl fill:#EDE7F6,stroke:#4527A0,stroke-width:2px,color:#000;
    classDef summary fill:#ECEFF1,stroke:#37474F,stroke-width:2px,color:#000;

    %% Part 0: Data Setup
    subgraph P0 [Part 0: Data Setup & Preprocessing]
        A[Raw Zip File: plates.zip] --> B[Unzip to Local Storage]
        B --> C[train_generator <br/> Clean Images]
        B --> D[test_generator <br/> Validation/Test Splits]
    end
    class P0,A,B,C,D data;

    %% Training Streams
    C --> Stream1[Stream A: Clean Baseline Models]
    C --> PreprocessBlur[Apply Heavy Gaussian Blur <br/> Kernels 7, 11, 15] 
    PreprocessBlur --> Stream2[Stream B: Blurred Robustness Models]
    C --> Stream3[Stream C: Reinforcement Learning Bandits]
    PreprocessBlur --> Stream3

    %% Stream 1: Clean Models
    subgraph S1 [Stream A: Clean Data CNNs]
        Stream1 --> M10[Model 1.0 <br/> Simple Conv + Flatten]
        M10 --> M11[Model 1.1 <br/> Regularized Baseline]
        M11 --> M12[Model 1.2 <br/> Deep Dropout CNN]
        M12 --> M13[Model 1.3 <br/> Multi-Scale Parallel CNN]
    end
    class S1,M10,M11,M12,M13 clean;

    %% Stream 2: Blurred Models
    subgraph S2 [Stream B: Blurred Data CNNs]
        Stream2 --> M20[Model 2.0 <br/> Simple 5x5 Kernel CNN]
        M20 --> M21[Model 2.1 <br/> Resizing & Upscaling CNN]
        M21 --> M22[Model 2.2 <br/> L2-Regularized Spatial CNN]
        M22 --> M34[Model 3.4 <br/> Frozen ResNet50 Transfer]
        M34 --> M35[Model 3.5 <br/> Fine-Tuned EfficientNetB0]
    end
    class S2,M20,M21,M22,M34,M35 blur;

    %% Stream 3: Reinforcement Learning Models
    subgraph S3 [Stream C: Reinforcement Learning Contextual Bandits]
        Stream3 --> M30[Model 3.0 <br/> Vanilla REINFORCE Policy Gradient]
        M30 --> M31[Model 3.1 <br/> High-Reward REINFORCE PG]
        M31 --> M32[Model 3.2 <br/> High-Penalty REINFORCE PG]
        M32 --> M33[Model 3.3 <br/> Clean Baseline PG RL]
    end
    class S3,M30,M31,M32,M33 rl;

    %% Convergence
    M13 --> Eval[Model Performance Metrics & History Plots]
    M22 --> Eval
    M35 --> Eval
    M33 --> Eval

    subgraph Evaluation [Final Output & Analysis]
        Eval --> Match[Validation/Test Loss & Accuracy Evaluation]
        Match --> Report[Interactive License Plate State Predictor]
    end
    class Evaluation,Eval,Match,Report summary;
```



## 📝 Summary of Results and Reflection

🏆 Project Scoreboard
| Experiment Stream | Model Designation | Architecture Strategy | Target Dataset | Test / Val Accuracy | Performance Level |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Stream A: Clean Data** | **Model 1.0** | Ultra-Simple Baseline CNN | Noise-Free Plates | **63.00%** | ⚠️ Severe Overfitting |
| | **Model 1.1** | Standard Regularized CNN | Noise-Free Plates | **71.80%** | 📈 Stable Improvement |
| | **Model 1.2** | Deeper Regularized CNN | Noise-Free Plates | **76.00%** | 🚀 High Accuracy |
| | **Model 1.3** | **Multi-Scale Parallel CNN** | Noise-Free Plates | **78.21%** | 👑 **Best Clean Performer** |
| **Stream B: Blurred Data** | **Model 2.0** | Simple $5 \times 5$ Kernel CNN | Heavy Gaussian Blur | **46.00%** | ⚠️ Weak Edge Learning |
| | **Model 2.1** | Upscaling + Baseline CNN | Heavy Gaussian Blur | **48.00%** | 📈 Moderate Generalization |
| | **Model 2.2** | **L2-Regularized Spatial CNN**| Heavy Gaussian Blur | **49.64%** | 🏆 **Best Blurred Performer** |
| | **Model 3.4** | ResNet50 Transfer (Frozen) | Heavy Gaussian Blur | **18.21%** | ❌ Bottleneck Information Loss |
| | **Model 3.5** | EfficientNetB0 (Fine-Tuned) | Heavy Gaussian Blur | **1.79%** | ❌ Optimization Failure |
| **Stream C: Bandit RL** | **Model 3.0** | Vanilla REINFORCE Agent | Heavy Gaussian Blur | **2.05%** | ❌ Sparse Reward Trap |
| | **Model 3.1** | High-Reward REINFORCE | Heavy Gaussian Blur | **1.56%** | ❌ Random Action Saturation |
| | **Model 3.2** | High-Penalty REINFORCE | Heavy Gaussian Blur | **1.95%** | ❌ Convergence Failure |
| | **Model 3.3** | Clean Baseline PG Agent | Noise-Free Plates | **1.46%** | ❌ Representation Failure |


### Clean Baseline CNN Evolution
Early unregularized baseline models quickly memorized plate text and background noise rather than learning reusable state design features, creating a large generalization gap. Adding Dropout, Batch Normalization, and weight decay steadily closed that gap, while switching from a purely stacked architecture to parallel feature extraction in **Model 1.3**—combining fine `3x3` edge filters with broader `5x5` color and layout filters—lifted test accuracy to **78.21%** while keeping the network lightweight.

### Handling Environmental Noise & Gaussian Blur
Calibrating synthetic degradation was critical: excessive blur wiped out usable signal, whereas moderate Gaussian blur forced the network to stop relying on individual characters and focus on macro visual cues like background color gradients and layout geometry. Under these blurred conditions, **Model 2.2** learned to classify plates from those broader spatial patterns rather than readable text, reaching **49.64%** test accuracy across 56 classes.

### Why Lightweight Custom CNNs Beat Pre-Trained Backbones Here
It is somewhat expected that general-purpose pre-trained models struggle here: they were trained on crisp, general natural imagery and aren't built for heavily blurred plates where fine details are nearly gone. By contrast, the custom CNNs were tailored specifically to this niche task—allowing **Model 2.2** to capture macro layout and color patterns under heavy blur (**49.64%** test accuracy) and **Model 1.3** to excel on clean plates (**78.21%** test accuracy). Overall, this highlights how a heavy "jack-of-all-trades" backbone can carry extra size and complexity while still trailing a focused, task-specific model.

<img width="1604" height="763" alt="image" src="https://github.com/user-attachments/assets/ad0a5231-c2b6-4e81-954d-6348cbe107f3" />

### Reinforcement Learning Contextual Bandit Takeaways
Framing 56-class image classification as a REINFORCE contextual bandit highlighted how difficult sparse scalar rewards make representation learning from scratch. Without dense per-class gradient feedback, random exploration struggled across a 56-action space—reinforcing that standard supervised cross-entropy loss is far better suited for spatial pattern classification than policy-gradient bandit rewards.

## 📝 Future Improvements and Suggestions (Input from Roundtable Sessions)

* **Expanding to Canadian License Plates:** A common suggestion from peers was adding Canadian provincial and territorial plates. While assembling a Canadian dataset would likely be smaller in scope than covering all of the United States, there was no ready-to-use dataset available—and Canadian provinces still feature plenty of distinct plate designs. For this project, prioritizing timeline constraints, image quality, and sample volume made a pre-built dataset covering all 50 US states, Washington, D.C., and US territories the most practical choice, though building or sourcing a Canadian set remains a strong next step.
* **Filtering to Top/Default Designs per Class:** Another major takeaway was curating the dataset down to the most common or standard plate designs per state rather than keeping every variant. Right now, many specialty and vanity plates across states share nearly identical backgrounds, colors, or layouts, which introduces avoidable visual ambiguity. Restricting each class to its top 2–3 most common or default designs should substantially reduce confusion and boost classification accuracy.


