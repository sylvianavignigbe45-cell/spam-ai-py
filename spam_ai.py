from sklearn.feature_extraction.text import CountVectorizer 
from sklearn.naive_bayes import MultinomialNB


messages = [ 
      "Win money now",
      "Limited offer",
      "Congratulations you won",
      "Hello friend", 
      "How are you",
      "Let's meet tomorrow"
] 

# labels (spam = 1, not spam = 0)
labels = [1, 1, 1, 0, 0, 0]

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(messages)

model = MultinomialNB()
model.fit(X, labels)

msg = input("Enter a message: ")
msg_transformed = vectorizer.transform([msg])

prediction = model.predict(msg_transformed)

if prediction[0] == 1: 
    print("Spam message!")
else:
    print("Not spam")    