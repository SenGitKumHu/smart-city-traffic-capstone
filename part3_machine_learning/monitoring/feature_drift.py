baseline_temp_mean = 280
current_temp_mean = 295

drift = abs(
    current_temp_mean -
    baseline_temp_mean
)

if drift > 10:

    status = "ALERT"