import polars as pl

def load_category_data(upc_path, movement_path):
    # Загрузка данных 
    upc = pl.read_csv(upc_path, encoding="utf8-lossy")
    movement = pl.read_csv(
                            movement_path,
                            encoding="utf8-lossy",
                            schema_overrides={
                                "STORE": pl.Int64,
                                "UPC": pl.Int64,
                                "WEEK": pl.Int64,
                                "MOVE": pl.Float64,
                                "PRICE": pl.Float64,
                                "QTY": pl.Float64,
                                "PROFIT": pl.Float64,
                                "SALE": pl.String,
                                "OK": pl.Int64,
                            },
                            infer_schema_length=10000
    )

    # Перевод названий колонок к нижнему регистру 
    upc = upc.rename({c: c.lower() for c in upc.columns})
    movement = movement.rename({c: c.lower() for c in movement.columns})

    # Предобработка данных 
    movement_clean = (
        movement
        .filter(pl.col("ok") == 1) # Оставляем нормальные данные 
        .filter(pl.col("qty") > 0) # Выбираем недели, где категории 
        .with_columns(
            (pl.col("price") / pl.col("qty")).alias("unit_price") # Добавляем цену за единицу
        )
        .filter(pl.col("move") > 0) 
        .filter(pl.col("unit_price") > 0)
        .select([
            "store", "upc", "week", "move", "qty", "price",
            "unit_price", "sale", "profit", "ok"
        ])
    )

    # Присоедияем описание SKU
    df = movement_clean.join(
                            upc.select(["upc", "descrip", "size", "case", "nitem", "com_code"]),
                            on="upc",
                            how="left"
    )

    print("DF STATISTIC: ")
    print("movement raw:", movement.shape)
    print("movement clean:", movement_clean.shape)
    print("joined df:", df.shape)

    print("---" * 50)

    print(
        df.select([
            pl.col("move").min().alias("min_move"),
            pl.col("move").max().alias("max_move"),
            pl.col("unit_price").min().alias("min_unit_price"),
            pl.col("unit_price").max().alias("max_unit_price"),
            pl.col("week").min().alias("min_week"),
            pl.col("week").max().alias("max_week"),
            pl.col("store").n_unique().alias("n_stores"),
            pl.col("upc").n_unique().alias("n_upcs"),
        ])
    )

    top_skus = (
        df.group_by(["upc", "descrip", "size"])
        .agg([
            pl.col("move").sum().alias("total_units"),
            pl.col("store").n_unique().alias("n_stores"),
            pl.col("week").n_unique().alias("n_weeks"),
            pl.col("unit_price").mean().alias("avg_price"),
            pl.col("unit_price").std().alias("price_sd"),
        ])
        .sort("total_units", descending=True)
    )

    sku_candidates = top_skus.filter(
        ~pl.col("descrip").str.contains("DISPLAY|CASE CODE|FULL CASE", literal=False)
    )

    print("---" * 50)
    print("TOP-10 MOST POPULAR SKUS")
    print( 
        sku_candidates.select([
            "upc", "descrip", "size", "total_units", "n_stores", "n_weeks", "avg_price", "price_sd"
        ])
        .head(10)
    )
    
    return df