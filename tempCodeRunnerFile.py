eklenecek_degerler = [0.2, 0.6, 0.8]
data['Genetik'] = np.random.choice(eklenecek_degerler, size=len(data) , p=[0.33 , 0.34 , 0.33])
data['Genetik'].value_counts()