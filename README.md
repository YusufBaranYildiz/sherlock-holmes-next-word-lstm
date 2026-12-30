{
 "metadata": {
  "kernelspec": {
   "language": "python",
   "display_name": "Python 3",
   "name": "python3"
  },
  "language_info": {
   "name": "python",
   "version": "3.13.16",
   "mimetype": "text/x-python",
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "pygments_lexer": "ipython3",
   "nbconvert_exporter": "python",
   "file_extension": ".py"
  },
  "kaggle": {
   "accelerator": "none",
   "dataSources": [],
   "dockerImageVersionId": 28755,
   "isInternetEnabled": false,
   "language": "python",
   "sourceType": "notebook",
   "isGpuEnabled": false
  }
 },
 "nbformat_minor": 4,
 "nbformat": 4,
 "cells": [
  {
   "cell_type": "markdown",
   "source": [
    "## Amaç\n",
    "\n",
    "Bu çalışmanın amacı, Sherlock Holmes metni üzerinde kelime düzeyinde bir sonraki kelimeyi tahmin eden LSTM tabanlı bir dil modeli eğitmektir. Metin NLTK ile tokenize edilmiş, yalnızca harf içeren tokenlar tutulmuş, en az iki kez geçen kelimeler ve bilinmeyen token sözlüğe alınmış, altı kelimelik kayan pencereyle beş kelimelik girdiler ve hedef kelimeler üretilmiştir. Keras modeli Embedding, SpatialDropout, LSTM, Dropout ve softmax çıkış katmanından oluşturulmuştur."
   ],
   "metadata": {}
  },
  {
   "cell_type": "code",
   "source": "import nltk\nfrom nltk.tokenize import word_tokenize\nnltk.download('punkt')\nnltk.download('punkt_tab')\n\n# load data\nwith open('/kaggle/input/datasets/yusufbaranyildiz/nlpredict/sherlock-holm.es_stories_plain-text_advs.txt', 'r', encoding='utf-8') as f:\n    df = f.read().lower()\n\ndf = word_tokenize(df)\nprint(\"Total Tokens:\", len(df))",
   "metadata": {
    "_uuid": "8f2839f25d086af736a60e9eeb907d3b93b6e0e5",
    "_cell_guid": "b1076dfc-b9ad-4769-8c92-a6c4dae69d19",
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-23T22:46:42.185792Z",
     "iopub.execute_input": "2026-12-23T22:46:42.185991Z",
     "iopub.status.idle": "2026-12-23T22:46:46.628319Z",
     "shell.execute_reply.started": "2026-12-23T22:46:42.185971Z",
     "shell.execute_reply": "2026-12-23T22:46:46.627468Z"
    }
   },
   "outputs": [
    {
     "name": "stderr",
     "text": "[nltk_data] Downloading package punkt to /usr/share/nltk_data...\n[nltk_data]   Package punkt is already up-to-date!\n[nltk_data] Downloading package punkt_tab to /usr/share/nltk_data...\n[nltk_data]   Package punkt_tab is already up-to-date!\n",
     "output_type": "stream"
    },
    {
     "name": "stdout",
     "text": "Total Tokens: 125772\n",
     "output_type": "stream"
    }
   ],
   "execution_count": 1
  },
  {
   "cell_type": "code",
   "source": "import pandas as pd\nimport numpy as np\n\ndf = pd.Series(df)\ndf = df[df.str.isalpha()]\nvc = df.value_counts()\nvocab = pd.Index(['<unk>']).append(vc[vc >= 2].index)\ndf = vocab.get_indexer(df).clip(0).astype(np.int64)\nlen(vocab), len(df)\n",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-23T22:47:01.166803Z",
     "iopub.execute_input": "2026-12-23T22:47:01.167193Z",
     "iopub.status.idle": "2026-12-23T22:47:01.246433Z",
     "shell.execute_reply.started": "2026-12-23T22:47:01.167168Z",
     "shell.execute_reply": "2026-12-23T22:47:01.245680Z"
    }
   },
   "outputs": [
    {
     "execution_count": 2,
     "output_type": "execute_result",
     "data": {
      "text/plain": "(4224, 102990)"
     },
     "metadata": {}
    }
   ],
   "execution_count": 2
  },
  {
   "cell_type": "code",
   "source": "w = np.lib.stride_tricks.sliding_window_view(df, 6)\nm = w[:, -1] != 0\nx, y = w[m, :-1].copy(), w[m, -1].copy()\nx.shape, y.shape\n",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-23T22:47:02.673725Z",
     "iopub.execute_input": "2026-12-23T22:47:02.674330Z",
     "iopub.status.idle": "2026-12-23T22:47:02.689707Z",
     "shell.execute_reply.started": "2026-12-23T22:47:02.674304Z",
     "shell.execute_reply": "2026-12-23T22:47:02.689014Z"
    }
   },
   "outputs": [
    {
     "execution_count": 3,
     "output_type": "execute_result",
     "data": {
      "text/plain": "((99589, 5), (99589,))"
     },
     "metadata": {}
    }
   ],
   "execution_count": 3
  },
  {
   "cell_type": "code",
   "source": "from tensorflow.keras import Sequential, layers, metrics, callbacks\n\nmodel = Sequential([\n    layers.Input((5,)),\n    layers.Embedding(len(vocab), 64),\n    layers.SpatialDropout1D(0.2),\n    layers.LSTM(128, dropout=0.2, recurrent_dropout=0.2),\n    layers.Dropout(0.3),\n    layers.Dense(len(vocab), activation='softmax')\n])\n\nmodel.compile(\n    optimizer='adam',\n    loss='sparse_categorical_crossentropy',\n    metrics=[metrics.SparseTopKCategoricalAccuracy(k=3, name='top3')]\n)\n\nes = callbacks.EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True)\nmodel.fit(x, y, batch_size=128, epochs=20, validation_split=0.1, callbacks=[es])\n",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-23T22:47:04.709752Z",
     "iopub.execute_input": "2026-12-23T22:47:04.710158Z",
     "iopub.status.idle": "2026-12-23T22:49:55.068752Z",
     "shell.execute_reply.started": "2026-12-23T22:47:04.710127Z",
     "shell.execute_reply": "2026-12-23T22:49:55.067979Z"
    }
   },
   "outputs": [
    {
     "name": "stdout",
     "text": "Epoch 1/20\n\u001b[1m701/701\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m18s\u001b[0m 18ms/step - loss: 6.2483 - top3: 0.1189 - val_loss: 6.1131 - val_top3: 0.1268\nEpoch 2/20\n\u001b[1m701/701\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m12s\u001b[0m 17ms/step - loss: 5.8691 - top3: 0.1490 - val_loss: 5.8660 - val_top3: 0.1715\nEpoch 3/20\n\u001b[1m701/701\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m12s\u001b[0m 17ms/step - loss: 5.6091 - top3: 0.1885 - val_loss: 5.6913 - val_top3: 0.2062\nEpoch 4/20\n\u001b[1m701/701\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m12s\u001b[0m 17ms/step - loss: 5.4226 - top3: 0.2155 - val_loss: 5.5656 - val_top3: 0.2239\nEpoch 5/20\n\u001b[1m701/701\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m12s\u001b[0m 17ms/step - loss: 5.2751 - top3: 0.2310 - val_loss: 5.5096 - val_top3: 0.2281\nEpoch 6/20\n\u001b[1m701/701\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m12s\u001b[0m 17ms/step - loss: 5.1626 - top3: 0.2414 - val_loss: 5.4917 - val_top3: 0.2353\nEpoch 7/20\n\u001b[1m701/701\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m12s\u001b[0m 17ms/step - loss: 5.0684 - top3: 0.2484 - val_loss: 5.4650 - val_top3: 0.2403\nEpoch 8/20\n\u001b[1m701/701\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m12s\u001b[0m 17ms/step - loss: 4.9866 - top3: 0.2544 - val_loss: 5.4447 - val_top3: 0.2429\nEpoch 9/20\n\u001b[1m701/701\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m12s\u001b[0m 17ms/step - loss: 4.9135 - top3: 0.2605 - val_loss: 5.4460 - val_top3: 0.2482\nEpoch 10/20\n\u001b[1m701/701\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m12s\u001b[0m 17ms/step - loss: 4.8462 - top3: 0.2649 - val_loss: 5.4414 - val_top3: 0.2543\nEpoch 11/20\n\u001b[1m701/701\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m12s\u001b[0m 17ms/step - loss: 4.7846 - top3: 0.2689 - val_loss: 5.4578 - val_top3: 0.2549\nEpoch 12/20\n\u001b[1m701/701\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m12s\u001b[0m 17ms/step - loss: 4.7300 - top3: 0.2728 - val_loss: 5.4577 - val_top3: 0.2557\n",
     "output_type": "stream"
    },
    {
     "execution_count": 4,
     "output_type": "execute_result",
     "data": {
      "text/plain": "<keras.src.callbacks.history.History at 0x7c1f96b93620>"
     },
     "metadata": {}
    }
   ],
   "execution_count": 4
  },
  {
   "cell_type": "code",
   "source": "def tahmin(metin, k=3):\n    t = pd.Series(word_tokenize(metin.lower()))\n    t = t[t.str.isalpha()]\n    idx = vocab.get_indexer(t)\n    if (idx == -1).any():\n        print(\"Sözlükte yok (<unk>):\", t[idx == -1].tolist())\n    ids = np.r_[np.zeros(5, int), idx.clip(0)][-5:]\n    p = model.predict(ids[None], verbose=0)[0]\n    p[0] = 0\n    i = np.argsort(p)[-k:][::-1]\n    return pd.DataFrame({'kelime': vocab[i], 'olasilik': np.round(p[i] * 100, 1)})\n",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-23T22:51:59.953849Z",
     "iopub.execute_input": "2026-12-23T22:51:59.954822Z",
     "iopub.status.idle": "2026-12-23T22:51:59.960804Z",
     "shell.execute_reply.started": "2026-12-23T22:51:59.954793Z",
     "shell.execute_reply": "2026-12-23T22:51:59.960053Z"
    }
   },
   "outputs": [],
   "execution_count": 5
  },
  {
   "cell_type": "code",
   "source": "tahmin(input(\"Cümle gir: \"))",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-23T22:53:25.461007Z",
     "iopub.execute_input": "2026-12-23T22:53:25.461464Z",
     "iopub.status.idle": "2026-12-23T22:53:28.323320Z",
     "shell.execute_reply.started": "2026-12-23T22:53:25.461437Z",
     "shell.execute_reply": "2026-12-23T22:53:28.322522Z"
    }
   },
   "outputs": [
    {
     "output_type": "stream",
     "name": "stdin",
     "text": "Cümle gir:  When I hear you give your\n"
    },
    {
     "execution_count": 8,
     "output_type": "execute_result",
     "data": {
      "text/plain": "    kelime  olasilik\n0      own       4.6\n1  majesty       3.0\n2   friend       1.8",
      "text/html": "<div>\n<style scoped>\n    .dataframe tbody tr th:only-of-type {\n        vertical-align: middle;\n    }\n\n    .dataframe tbody tr th {\n        vertical-align: top;\n    }\n\n    .dataframe thead th {\n        text-align: right;\n    }\n</style>\n<table border=\"1\" class=\"dataframe\">\n  <thead>\n    <tr style=\"text-align: right;\">\n      <th></th>\n      <th>kelime</th>\n      <th>olasilik</th>\n    </tr>\n  </thead>\n  <tbody>\n    <tr>\n      <th>0</th>\n      <td>own</td>\n      <td>4.6</td>\n    </tr>\n    <tr>\n      <th>1</th>\n      <td>majesty</td>\n      <td>3.0</td>\n    </tr>\n    <tr>\n      <th>2</th>\n      <td>friend</td>\n      <td>1.8</td>\n    </tr>\n  </tbody>\n</table>\n</div>"
     },
     "metadata": {}
    }
   ],
   "execution_count": 8
  },
  {
   "cell_type": "code",
   "source": "",
   "metadata": {
    "trusted": true
   },
   "outputs": [],
   "execution_count": null
  },
  {
   "cell_type": "markdown",
   "source": [
    "## Sonuç\n",
    "\n",
    "Ham metin 125.772 token içerirken harf filtresinden 102.990 token kaldı ve 4.224 kelimelik sözlük oluşturuldu. Kayan pencere sonucunda 99.589 örnekli `X` matrisi `(99.589, 5)` ve aynı uzunlukta hedef dizisi elde edildi. Kayıtlı eğitim 12 epoch sürdü. Doğrulama kaybı 6,1131'den 5,4577'ye düştü ve doğrulama top-3 doğruluğu %12,68'den %25,57'ye çıktı. `When I hear you give your` girdisi için ilk üç öneri `own` (%4,6), `majesty` (%3,0) ve `friend` (%1,8) olarak düşük olasılıklarla sıralandı. Sonuçlar modelin dil örüntülerini kısmen öğrendiğini, buna karşılık yalnızca beş kelimelik bağlam, küçük sözlük ve tek metinle eğitimin tahmin güvenini sınırladığını gösteriyor."
   ],
   "metadata": {}
  }
 ]
}
