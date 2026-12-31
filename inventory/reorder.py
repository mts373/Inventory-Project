def calculate_reorder(current_stock, forecast_daily_demand, lead_time_days,
                      safety_stock=0, on_order=0):
    current_stock = max(0, float(current_stock))
    lead_time_days = max(0, int(lead_time_days))
    safety_stock = max(0, float(safety_stock))
    on_order = max(0, float(on_order))
    daily = max(0, float(forecast_daily_demand))
    reorder_point = daily * lead_time_days + safety_stock
    inventory_position = current_stock + on_order
    quantity = max(0, round(reorder_point - inventory_position))
    return {
        "reorder_point": round(reorder_point, 2),
        "inventory_position": round(inventory_position, 2),
        "reorder_quantity": quantity,
        "status": "REORDER" if inventory_position <= reorder_point else "STOCK OK"
    }
