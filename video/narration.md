## s1
What is a used car worth, judging only from its photo?
We trained deep networks on tens of thousands of real adverts to find out.

## s2
Every advert has one front photo and a few specs: age, mileage, engine, fuel and gearbox.
The target is the asking price, on a log scale.
In total that is fifty-five thousand adverts, sixty-two makers and six hundred eighty-one car models, from the DVM-CAR dataset of UK listings.

## s3
But there is a trap. The same photo often appears in several adverts, when a car is relisted.
We found two hundred eighty-three such photos, and group them so they never straddle train and test.
Then a harder split holds out eighty-two car models entirely. The network never sees them in training.

## s4
Here is the model, drawn as an illustration.
A frozen CLIP vision transformer turns the photo into a single token.
The specs pass through periodic embeddings, which help the network use numbers like age and mileage.
The maker and model become identity tokens. In training they are randomly swapped for an unknown token.
So for a car model it has never seen, the photo stands in for the identity.
A small MLP combines everything into a log price, and we average five seeds.

## s5
How much can the photo tell us on its own?
Guessing the mean price is off by eighty-two percent.
A frozen CLIP probe gets that down to twenty and a half.
Fine tuning reaches seventeen point nine, and the larger L fourteen model, fifteen percent.
The saliency map shows why: the network looks at badges and grilles.

## s6
Now the headline, in mean absolute percentage error.
On car models seen in training, gradient boosted trees on specs are off by eight point nine four percent. The deep ensemble gets eight point oh six, and the bootstrap interval excludes zero.
On unseen models, trees with specs are off by sixteen and a half. Adding CLIP features helps, thirteen point five six, and the deep ensemble reaches twelve point five.
So the photo helps most when the car model is new.
On sixty-two percent of those test adverts, the fusion model is closer than the trees.

## s7
Does it transfer? On London Airbnb listings, with whole neighbourhoods held out, specs-only XGBoost is off by thirty point two percent.
The same deep recipe brings it down to twenty-five point eight.

## s8
There is also a live demo on the project website.
Code and results are on GitHub. Thanks for watching.
