# CoReNet-Integrating-Complementary-EEG-Responses-for-Short-Window-SSVEP-Decoding
<img width="861" height="357" alt="image" src="https://github.com/user-attachments/assets/ef1e914a-3a9a-4c3c-9e67-16f9ae6b5399" />

Fig. 1. Overall architecture of CoReNet. The framework consists of seven main stages: signal preprocessing, frequency-domain feature projection, cross-channel response extraction, response-selective channel refinement, multi-scale temporal response modeling, complementary response interaction, and classification output.
# Description
The document includes data preprocessing, as well as the construction and training of the model.
#Requisites
All models were tested using Pytorch. All the following steps are assumed to be carried out under these conditions.
# Preparation
First, all the datasets need to be downloaded. The Benchmark dataset and the BETA dataset  can be obtained from http://bci.med.tsinghua.edu.cn/download.html.
# Results
The figure shows the experimental results of the comparison method and the method presented in this paper. All the methods were experimentally tested under five different observation time windows.
<img width="722" height="830" alt="image" src="https://github.com/user-attachments/assets/f6c0bc3a-6636-47f0-abe5-b834f247dad6" />

Fig. 2. Classification performance of CoReNet and the comparison methods under different observation windows on (a) the Benchmark dataset and (b) the BETA dataset. (* denotes p<0.05; ** denotes p<0.01; and ***denotes p<0.001)
