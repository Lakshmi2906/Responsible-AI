database={
    "user1":{"name":"suba","data":"....."},
    "user2":{"name":"Usha","data":"....."}
}
def delete_user_data(user_id):
    if user_id in database:
        del database[user_id]
        print(f"User {user_id} data deleted.")
    else:
        print("Users not found.")
delete_user_data("user1")