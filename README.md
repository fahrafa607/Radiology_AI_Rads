# RADs

## Introduction
1. Early-warning diagnostic tool built using deep learning models like CNN and VGG16.
2. A multi-disease, multiclass classification for Brain MRI and Chest X-rays.
3. VGG16's strong feature of extraction and efficiency, makes it suitable for medical image classification.
4. VGG16's strong feature of extraction and efficiency, makes it suitable for medical image classification.

## Literature Review
1. Machine learning models like CNNs and transfer learning improves diagnostic accuracy for MRI, CT, and X-ray.
2. Deep learning automates brain tumor detection; e.g., GradCAM boosts interpretability and trust.
3. VGG16 Approach: Pretrained feature extraction with custom layers enables multi-disease brain MRI classification.
4. AI models detect multiple thoracic diseases(pneumonia, TB) and sometimes acts as early warning tools.

## Contribution
1. A unified system that handles two different imaging modalities: brain MRI and chest X-ray.
2. Two deep learning models instead one, each fine-tuned for its own dataset, improving accuracy and efficiency .
3. An early-warning design that flags potential abnormalities and encourages users to seek timely medical consultation.
4. A web interface that allows users to upload scans and receive predictions with confidence scores, enabling real-world, end-to-end usage.

## Mathods
**For Brain Tumor:**
1. Brain tumor Images were pre-processed with 300x300 size and different data Augmentation
2. Class imbalance was addressed by computing class weights i = N/(K.ni) so minority classes contributed more to the loss.
3. An EfficientNetB3 backbone with ImageNet-pretrained weights was used as a feature extractor,
4. Training is done using two phases and used Adam optimizer and categorical cross entropy loss

**For Chest X-ray:**
1. Chest X-ray images were resized to 300×300 and applied different data augmentation.
2. Class indices and per-class image counts were inspected to understand the distribution of samples across the three categories and check for imbalance.
3. A VGG16 backbone with and frozen weights was used as a fixed feature extractor for inputs.
4. Full model was compiled with Adam optimizer and categorical cross-entropy loss.

## Result
1. Brain Model 96% Accuracy
2. Chest Model 86% Accuracy
3. Streamlit Web Interface Instead of Flask
4.  Grad Cam Heat Map For Brain Scans
5.  No Heat Map for Chest Xray's

## Testing
1. Cross Validation Testing
2. Random Brain and Chest Images on the internet
3. Testing Multiple Data Sets and Balancing Data Sets
4. Comparing Different Models
5. Tested all functions on the web app are working

## Shortcomings
1. No Breast Cancer Model
2. Hard to find Large Data Sets
3. Multi Class Classification
4. Working on 2 different Multi Class Model

## Conclusion
1. Working on 2 Multi Class Models has challenges
2. This does not take away a radiologist's job
3. Different Models give different results depending on the data set
4. This project could help radiologist be more efficient

## References
[1] “AI in diagnostic imaging: Revolutionising accuracy and efficiency,” ScienceDirect, Jan. 2024, doi: 10.1016/j.cmpbup.2024.100146.
[2] M. Baklola et al., “Artificial intelligence in disease diagnostics: a comprehensive narrative review of current advances, applications, and future challenges in healthcare,”
Annals of Medicine and Surgery, vol. 87, no. 7, pp. 4237–4245, May 2025, doi: 10.1097/ms9.0000000000003423.
[3] R. Obuchowicz, M. Strzelecki, and A. Piórkowski, “Clinical Applications of Artificial Intelligence in Medical Imaging and Image Processing—A Review,” Cancers, vol.
16, no. 10, p. 1870, May 2024, doi: 10.3390/cancers16101870.
[4] R. Obuchowicz, M. Strzelecki, and A. Piórkowski, “Clinical Applications of Artificial Intelligence in Medical Imaging and Image Processing—A Review,” Cancers, vol.
16, no. 10, p. 1870, May 2024, doi: 10.3390/cancers16101870.
[5] M. S. Ahmed et al., “Joint Diagnosis of Pneumonia, COVID-19, and Tuberculosis from Chest X-ray Images: A Deep Learning Approach,” Diagnostics, vol. 13, no. 15, p.
2562, Aug. 2023, doi: 10.3390/diagnostics13152562.


