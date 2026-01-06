# DNN Speech Recognizer with CTC Loss

This repository contains an end-to-end **automatic speech recognition (ASR)** system built using deep neural networks. The project explores multiple neural architectures for acoustic modeling and implements a final model that combines convolutional and bidirectional recurrent layers trained with **Connectionist Temporal Classification (CTC)** loss.

The work is based on the LibriSpeech dataset and focuses on understanding model behavior, architectural trade-offs, and training stability rather than achieving production-level transcription accuracy.

---

## Project Overview

The ASR pipeline consists of three main stages:

1. **Feature Extraction**  
   Raw audio waveforms are converted into normalized **spectrogram features** that capture time–frequency information suitable for speech recognition.

2. **Acoustic Modeling**  
   Deep neural networks map acoustic features to character-level probability distributions.

3. **Decoding**  
   CTC decoding is used to convert model outputs into predicted transcriptions.

---

## Implemented Models

Several architectures were implemented and compared:

- **Model 0:** Simple RNN baseline  
- **Model 1:** RNN + Batch Normalization + TimeDistributed Dense  
- **Model 2:** CNN + RNN + TimeDistributed Dense  
- **Model 3:** Deep RNN (stacked recurrent layers)  
- **Model 4:** Bidirectional RNN  
- **Final Model:** CNN + Batch Normalization + Bidirectional GRU + TimeDistributed Dense  

Each model was trained for at least 20 epochs, and their performance was analyzed using training and validation loss.

---

## Final Model Architecture

The final acoustic model includes:

- **1D Convolutional Layer** for local temporal feature extraction and sequence length reduction  
- **Batch Normalization** to stabilize training  
- **Bidirectional GRU** to capture both past and future context  
- **TimeDistributed Dense Layer** with 29 output units (characters + CTC blank)  
- **Softmax Output** compatible with CTC loss  

Because the model includes a convolutional layer, an explicit `output_length` function is defined to correctly align predictions during CTC training and decoding.

---

## Results

- Deeper and bidirectional models trained more stably than shallow architectures  
- CNN + RNN models showed sensitivity to CTC alignment and sometimes produced unstable loss values  
- The final model achieved the lowest training loss and competitive validation loss  
- Predicted transcriptions demonstrate learned phonetic structure and word boundaries, despite character-level errors

Example output:

**True:**  
`her father is a most remarkable person to say the least`

**Predicted:**  
`hef faother es a most remarkabe person to sa the last`

---

## Limitations

- Character-level decoding without an external language model  
- Trained on a reduced subset of LibriSpeech for computational efficiency  
- No beam search or language model rescoring  

These limitations were intentional to keep the project focused on acoustic modeling.

---

## Possible Improvements

- Add a language model during decoding  
- Train on larger LibriSpeech subsets  
- Experiment with MFCC or raw audio features  
- Apply beam search decoding with language model integration  

---

## Tech Stack

- Python  
- Keras / TensorFlow  
- LibriSpeech dataset  
- NumPy, Matplotlib  
