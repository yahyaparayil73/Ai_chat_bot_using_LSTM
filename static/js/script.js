async function sendMessage() {

    const input = document.getElementById("message")

    const msg = input.value

    if(!msg) return

    const chatbox = document.getElementById("chatbox")

    chatbox.innerHTML += `
        <div class="flex justify-end">
            <div class="bg-green-500 text-white p-3 rounded-lg">
                ${msg}
            </div>
        </div>
    `

    input.value = ""

    const response = await fetch("/chat", {

        method: "POST",

        headers: {
            "Content-Type":"application/json"
        },

        body: JSON.stringify({
            message: msg
        })

    })

    const data = await response.json()

    chatbox.innerHTML += `
        <div class="flex justify-start">
            <div class="bg-gray-200 p-3 rounded-lg">
                ${data.response}
            </div>
        </div>
    `

    chatbox.scrollTop = chatbox.scrollHeight
}