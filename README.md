# LSTM-next-work-prediction

Next-word prediction with an LSTM network trained on the text of Shakespeare's *Hamlet*. A Streamlit app takes a few words and returns the word the model thinks comes next.

## How it works

**Data.** `hamlet.txt` is the `shakespeare-hamlet.txt` file from the NLTK Gutenberg corpus (the notebook downloads it and writes it to disk).

**Preprocessing** (`experiemnts.ipynb`):

- The text is lower-cased and tokenised with the Keras `Tokenizer`, giving a vocabulary of 4,818 entries.
- Each line is turned into n-gram sequences: for a line of tokens `[a, b, c, d]` the training sequences are `[a, b]`, `[a, b, c]`, `[a, b, c, d]`.
- Sequences are pre-padded to the longest length (14). The first 13 tokens are the input and the last token is the label, one-hot encoded over the vocabulary.
- The sequences are split 80/20 into train and test sets.

**Model.** A Keras `Sequential` network:

| Layer | Details |
| --- | --- |
| Embedding | 4,818 words to 100 dimensions, input length 13 |
| LSTM | 150 units, returns sequences |
| Dropout | 0.2 |
| LSTM | 100 units |
| Dense | 4,818 units, softmax |

It is compiled with Adam and categorical cross-entropy, and trained for up to 50 epochs with an early-stopping callback on validation loss (patience 3).

The notebook also contains a cell that defines the same architecture with GRU layers in place of the LSTM layers. Whichever of the two model cells is run last is the one that gets trained. The model files in this repository contain LSTM layers.

**Prediction.** The app tokenises the input, keeps the last 13 tokens, pads, and returns the word with the highest predicted probability.

## Files

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit app |
| `experiemnts.ipynb` | Data download, preprocessing, model definition and training |
| `hamlet.txt` | Training text |
| `next_word_lstm.h5` | Trained model loaded by `app.py` |
| `next_word_lstm_model_with_early_stopping.h5` | A second saved model with the same architecture; not loaded by the app |
| `tokenizer.pickle` | Tokenizer saved by the notebook (the app rebuilds its tokenizer from `hamlet.txt` instead) |
| `requirements.txt` | Python dependencies |

## Running it

```bash
git clone https://github.com/Naman-r2/LSTM-next-work-prediction.git
cd LSTM-next-work-prediction

python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Type a phrase (the default is "To be or not to") and press **Predict Next Word**. Run the command from the repository root, because the app opens `next_word_lstm.h5` and `hamlet.txt` by relative path.

To retrain, run `experiemnts.ipynb`. It needs `nltk` as well, which is not listed in `requirements.txt`:

```bash
pip install nltk
```

## Notes

- The model is heavily overfit. In the training log saved in the notebook, training accuracy reaches about 0.41 after 50 epochs while validation accuracy stays near 0.06 and validation loss rises throughout. Hamlet is a small corpus (about 4,000 lines) for a 4,818-word vocabulary, so treat the predictions as a demonstration of the technique rather than a useful language model.
- The vocabulary is Hamlet's, in its original spelling. Words that do not appear in the play are ignored when the input is tokenised.
- The `.h5` files were saved with an older Keras version. `app.py` wraps the `LSTM` layer to drop the legacy `time_major` argument so they load on current TensorFlow releases.
- `requirements.txt` does not pin versions.
