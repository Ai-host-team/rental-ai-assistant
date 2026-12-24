# Результаты Semantic Intent ML

Победитель по validation — `e5_logistic`.

```text
          model encoder algorithm  validation_macro_f1  cpu_latency_p95_ms  artifact_bytes  test_macro_f1  weighted_f1  accuracy  cold_load_seconds                   platform machine  torch_threads  single_p50_ms  single_p95_ms  batch_throughput_per_second  process_peak_ram_mb                        ram_scope device  sample_size  repeats  batch_size
     minilm_knn  minilm       knn             0.601771           25.988861       493833124       0.605933     0.657596  0.647144           5.541342 macOS-26.1-arm64-arm-64bit   arm64            4.0      24.445355      28.386643                   203.523184           870.796875 process_lifetime_high_water_mark    cpu        256.0      3.0        32.0
minilm_logistic  minilm  logistic             0.668472           22.062596       487824090       0.649034     0.686906  0.684613           5.539572 macOS-26.1-arm64-arm-64bit   arm64            4.0      21.603896      24.104950                   240.876417           876.453125 process_lifetime_high_water_mark    cpu        256.0      3.0        32.0
     minilm_svc  minilm       svc             0.663168           21.235848       487917898       0.630338     0.663447  0.670062           5.488859 macOS-26.1-arm64-arm-64bit   arm64            4.0      21.834521      24.358810                   243.930037           902.343750 process_lifetime_high_water_mark    cpu        256.0      3.0        32.0
         e5_knn      e5       knn             0.631319           24.158919       494326748       0.611859     0.638903  0.637323           5.692961 macOS-26.1-arm64-arm-64bit   arm64            4.0      25.304792      27.740631                   222.315277           869.000000 process_lifetime_high_water_mark    cpu        256.0      3.0        32.0
    e5_logistic      e5  logistic             0.697923           20.610575       488317803       0.676669     0.711998  0.709713           5.403613 macOS-26.1-arm64-arm-64bit   arm64            4.0      21.186521      23.540223                   209.364145           898.718750 process_lifetime_high_water_mark    cpu        256.0      3.0        32.0
         e5_svc      e5       svc             0.697418           21.968594       488411611       0.686311     0.720190  0.720989           5.425225 macOS-26.1-arm64-arm-64bit   arm64            4.0      21.357417      24.320677                   224.820218           892.171875 process_lifetime_high_water_mark    cpu        256.0      3.0        32.0
```

Сравнение относится к фиксированному учебному корпусу Refined. Независимая оценка на реальных гостях не проведена. Разбор близких намерений находится в close_intent_errors.csv. Столбцы Macro F1 подвыборок используют общий словарь 61 класса, поэтому их следует читать вместе с размером и покрытием классов.
