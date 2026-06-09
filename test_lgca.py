from lgca import get_lgca

lgca = get_lgca(
    geometry="1d",
    interaction="random_walk",
    dims=50,
)

lgca.timeevo(timesteps=50)
print("Biolgca working")
