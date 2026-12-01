
<?php

function oldValue($name, $default = "") {
    return htmlspecialchars(
        (string) ($_POST[$name] ?? $default),
        ENT_QUOTES,
        "UTF-8"
    );
}

$baseCity = "Tehran";
$prediction = null;
$error = null;

if ($_SERVER["REQUEST_METHOD"] === "POST") {

    $destinationZone = $_POST["destination_zone"] ?? "";

    $orderData = [
        "weight" => (int) ($_POST["weight"] ?? 0),
        "items_count" => (int) ($_POST["items_count"] ?? 0),

        "base_city" => $baseCity,
        "destination_city" => trim($_POST["destination_city"] ?? ""),

        // نام محله یا محدوده مقصد
        "destination_region" => trim(
            $_POST["destination_region"] ?? ""
        ),

        // شماره منطقه شهرداری تهران
        "destination_zone" => $destinationZone === ""
            ? null
            : (int) $destinationZone,

        "product_category" => trim(
            $_POST["product_category"] ?? ""
        ),

        "shipping_date" => $_POST["shipping_date"] ?? "",

        "package_count" => (int) ($_POST["package_count"] ?? 0),

        "carrier_name" => trim(
            $_POST["carrier_name"] ?? ""
        ),

        "service_type" => trim(
            $_POST["service_type"] ?? ""
        )
    ];

    $jsonData = json_encode(
        $orderData,
        JSON_UNESCAPED_UNICODE
    );

    $ch = curl_init(
        "http://127.0.0.1:8000/predict-real-cost"
    );

    curl_setopt_array($ch, [
        CURLOPT_POST => true,
        CURLOPT_POSTFIELDS => $jsonData,

        CURLOPT_HTTPHEADER => [
            "Content-Type: application/json",
            "Accept: application/json"
        ],

        CURLOPT_RETURNTRANSFER => true,
        CURLOPT_CONNECTTIMEOUT => 5,
        CURLOPT_TIMEOUT => 15
    ]);

    $response = curl_exec($ch);

    $httpCode = curl_getinfo(
        $ch,
        CURLINFO_HTTP_CODE
    );

    if ($response === false) {

        $error = "Connection error: " . curl_error($ch);

    } else {

        $result = json_decode($response, true);

        if ($httpCode === 200) {

            $prediction = $result["predicted_real_cost"] ?? null;

        } else {

            $error = "API Error ($httpCode): " .
                ($result["detail"] ?? $response);
        }
    }

    // در PHP 8.5 نیازی به curl_close() نیست.
}
?>

<!DOCTYPE html>
<html lang="fa" dir="rtl">

<head>
    <meta charset="UTF-8">

    <meta name="viewport"
          content="width=device-width, initial-scale=1.0">

    <title>تخمین هزینه ارسال</title>
</head>

<body>

<h2>فرم آزمایشی سفارش</h2>

<form method="POST">

    <label>وزن بسته (گرم):</label>

    <input
        type="number"
        name="weight"
        value="<?= oldValue('weight', '2500') ?>"
        min="1"
        required
    >

    <br><br>


    <label>تعداد کالا:</label>

    <input
        type="number"
        name="items_count"
        value="<?= oldValue('items_count', '2') ?>"
        min="1"
        required
    >

    <br><br>


    <label>شهر مبدا: Tehran</label>

    <br><br>


    <label>شهر مقصد:</label>

    <input
        type="text"
        name="destination_city"
        value="<?= oldValue('destination_city', 'Tehran') ?>"
        required
    >

    <br><br>


    <label>نام محله یا محدوده مقصد:</label>

    <input
        type="text"
        name="destination_region"
        value="<?= oldValue('destination_region', 'جنت‌آباد') ?>"
    >

    <br><br>


    <label>شماره منطقه شهرداری تهران:</label>

    <input
        type="number"
        name="destination_zone"
        value="<?= oldValue('destination_zone', '5') ?>"
        min="1"
        max="22"
    >

    <br><br>


    <label>دسته‌بندی کالا:</label>

    <input
        type="text"
        name="product_category"
        value="<?= oldValue('product_category', 'Laptop') ?>"
        required
    >

    <br><br>


    <label>تاریخ ارسال:</label>

    <input
        type="date"
        name="shipping_date"
        value="<?= oldValue('shipping_date', date('Y-m-d')) ?>"
        required
    >

    <br><br>


    <label>تعداد بسته:</label>

    <input
        type="number"
        name="package_count"
        value="<?= oldValue('package_count', '1') ?>"
        min="1"
        required
    >

    <br><br>


    <label>شرکت حمل:</label>

    <input
        type="text"
        name="carrier_name"
        value="<?= oldValue('carrier_name', 'Tipax') ?>"
        required
    >

    <br><br>


    <label>نوع سرویس:</label>

    <select name="service_type">

        <option value="Normal"
            <?= oldValue('service_type', 'Normal') === 'Normal'
                ? 'selected'
                : '' ?>>
            Normal
        </option>

        <option value="Express"
            <?= oldValue('service_type') === 'Express'
                ? 'selected'
                : '' ?>>
            Express
        </option>

        <option value="Special"
            <?= oldValue('service_type') === 'Special'
                ? 'selected'
                : '' ?>>
            Special
        </option>

    </select>

    <br><br>


    <button type="submit">
        محاسبه هزینه ارسال
    </button>

</form>


<?php if ($prediction !== null): ?>

    <h3>
        هزینه تخمینی:

        <?= number_format((float) $prediction) ?>

        تومان
    </h3>

<?php endif; ?>


<?php if ($error !== null): ?>

    <p style="color: red;">
        <?= htmlspecialchars(
            (string) $error,
            ENT_QUOTES,
            "UTF-8"
        ) ?>
    </p>

<?php endif; ?>

</body>
</html>
